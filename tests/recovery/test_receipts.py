import datetime as dt
import json
from unittest.mock import AsyncMock, Mock, patch

from binance_common.errors import BadRequestError

from tests.fixtures.history import BN, NOW, HistoryCase
from trading.domain.market import AccountPositions
from trading.domain.order import ActionKind
from trading.domain.position import StrategyTag
from trading.engine import engine
from trading.engine.scanner import ScanOutcome
from trading.markets.binance.data import BinanceMarketData


class ReceiptsTests(HistoryCase):
    async def test_receipt_journal_failure_saves_snapshot_before_waiting_for_account(
        self,
    ):
        original = self.state._append_order_event

        def fail_receipt(event):
            if event["type"] == "receipt":
                raise PermissionError("receipt unavailable")
            original(event)

        with (
            patch.object(self.state, "_append_order_event", side_effect=fail_receipt),
            self.assertLogs(level="ERROR"),
        ):
            order = await self.simulate_interrupted_receipt(ActionKind.ADD)
        self.gateway.query_order.side_effect = TimeoutError()
        self.gateway.position_amount.return_value = (2, 103)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], order.client_order_id)
        self.assertEqual(trade["confirmed_time"], NOW.isoformat())
        self.assertEqual(trade["average_price"], 103)
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 1)
        self.gateway.query_order.assert_awaited_once()
        self.gateway.submit.assert_not_awaited()

    async def test_receipt_survives_intervening_snapshot_without_publishing_incomplete_cost(
        self,
    ):
        order = await self.simulate_interrupted_receipt(ActionKind.ADD)
        self.assertFalse(self.rows("trades"))
        self.state.save()
        self.start()
        self.gateway.position_amount.return_value = (4, 103)
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "101.8",
        }
        await self.process(now=NOW + dt.timedelta(days=40))
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], order.client_order_id)
        self.assertEqual(
            (
                trade["quantity"],
                trade["fill_price"],
                trade["entry_price"],
                trade["average_price"],
                trade["remaining_quantity"],
            ),
            (1, 100.2, 103, 103, 4),
        )
        self.assertEqual(trade["confirmed_time"], NOW.isoformat())
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 103)
        self.gateway.submit.assert_not_awaited()

    async def test_interrupted_close_flat_account_preserves_confirmed_cooldown(self):
        order = await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.state.save()
        self.start()
        self.gateway.query_order.side_effect = BadRequestError("gone", -2013)
        self.gateway.confirm_no_exposure = AsyncMock(return_value=True)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.gateway.confirm_no_exposure.assert_not_awaited()
        self.gateway.query_order.assert_awaited_once_with(BN, order.client_order_id)
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], order.client_order_id)
        self.assertEqual(trade["tp_count"], 1)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active(NOW.timestamp())
        )
        self.gateway.submit.assert_not_awaited()

    async def test_interrupted_receipt_does_not_need_another_order_result(self):
        order = await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        self.gateway.query_order.side_effect = TimeoutError()
        self.gateway.position_amount.return_value = (0, 0)
        later = NOW + dt.timedelta(days=40)
        with patch.object(
            engine, "market_time", side_effect=lambda now=None: now or later
        ):
            self.assertEqual(await self.process(now=later), ScanOutcome.PROCESSED)
        self.assertFalse(
            self.state.pending_symbols() or self.state.snapshot().positions
        )
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(
            (trade["execution_id"], trade["close_status"]),
            (order.client_order_id, "full"),
        )
        [row] = self.report_rows()
        self.assertEqual(row["平仓时间"], NOW.strftime("%Y-%m-%d %H:%M:%S"))
        self.assertTrue((self.root / "logs/close_records_2026.xlsx").is_file())
        self.assertFalse((self.root / "logs/close_records_2027.xlsx").exists())
        self.gateway.query_order.assert_awaited_once_with(BN, order.client_order_id)
        self.gateway.submit.assert_not_awaited()

    async def test_incomplete_or_mismatched_receipt_requeries_without_fake_fill(self):
        order = await self.simulate_interrupted_receipt(ActionKind.ADD)
        self.state.save()
        initial = json.loads(self.path.read_bytes())
        valid = initial["PENDING_ORDERS"][BN]["receipt"]
        for invalid in (
            {
                "client_order_id": order.client_order_id,
                "confirmed_time": NOW.isoformat(),
            },
            valid | {"client_order_id": "at-different"},
            valid | {"executed_quantity": -3},
            valid | {"confirmed_time": "bad"},
            valid | {"symbol": "DIFFERENT"},
            valid | {"position_id": "different"},
            valid | {"action": "CLOSE"},
        ):
            with self.subTest(invalid=invalid):
                initial["PENDING_ORDERS"][BN]["receipt"] = invalid
                self.path.write_bytes(json.dumps(initial).encode())
                with self.assertLogs(level="WARNING"):
                    self.start()
                self.gateway.query_order.reset_mock()
                self.gateway.query_order.return_value = {"status": "NEW"}
                self.assertEqual(await self.process(), ScanOutcome.PENDING)
                self.gateway.query_order.assert_awaited_once_with(
                    BN, order.client_order_id
                )
                self.assertEqual(
                    self.state.pending_order(BN).client_order_id, order.client_order_id
                )
                self.assertFalse(self.state.history.unwritten)
                self.gateway.submit.assert_not_awaited()

    async def test_interrupted_confirmed_close_with_flat_evidence_and_later_timeout(
        self,
    ):
        order = await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["execution_id"], order.client_order_id)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active(NOW.timestamp())
        )
        self.gateway.submit.assert_not_awaited()

    async def test_new_exposure_uses_next_cycle_not_cached_scan_slot(self):
        order = self.pending_fill(ActionKind.ADD)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (1, 101)
        data = BinanceMarketData(self.gateway, Mock())
        data.cache.bootstrap_attempted = True
        data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        data.end_slot = AsyncMock()
        data.fetch_bars = self.data.fetch_bars
        data.wait_ready = self.data.wait_ready
        data.oi_5m = self.data.oi_5m
        data.oi_history = self.data.oi_history
        self.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": 101}]
        )
        self.engine.strategy.data = data
        await self.engine.run_market_cycle(NOW)
        self.assertEqual(data.begin_slot.await_args.args[0], ())
        self.gateway.positions.assert_not_awaited()
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual(data.begin_slot.await_args.args[0], (BN,))
        self.gateway.positions.assert_awaited_once_with(BN)
        new = self.state.snapshot().positions[BN]
        self.assertNotEqual(new.position_id, order.intent.position.position_id)
        self.assertEqual(new.strategy, (StrategyTag.N,))
        self.gateway.submit.assert_not_awaited()
