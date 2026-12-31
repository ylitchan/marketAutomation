import asyncio
import datetime as dt
import json
import tempfile
import threading
import unittest
from contextlib import closing, contextmanager
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from openpyxl import load_workbook

import autoTrade_pm_refactored as t
from close_report import rebuild_close_report

NOW = dt.datetime(2026, 12, 30, 10, tzinfo=t.MARKET_TIMEZONE)
BN, A = "TESTUSDT", "600000"


def bars(price=100, volume=5):
    return t.MarketBars(
        tuple(range(30)),
        (100,) * 30,
        (105,) * 30,
        (95,) * 30,
        (100,) * 29 + (price,),
        (10,) * 29 + (volume,),
    )


def held(**changes):
    values = {
        "take_profit": 125,
        "stop_loss": 85,
        "position_side": t.PositionSide.LONG,
        "entry_price": 100,
        "name": BN,
        "date": 20261229,
        "strategy": (t.StrategyTag.BZ,),
        "guard": t.OIStop(open_interest=100),
        "stop_atr_sign": -1,
    }
    return t.Position(**(values | changes))


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gateway = Mock()
        self.gateway.position_amount = AsyncMock(return_value=(0, 0))
        self.gateway.submit = AsyncMock()
        self.gateway.query_order = AsyncMock()
        self.notifications = Mock(send=AsyncMock())
        self.start()

    def start(self, market="AUTOBN"):
        self.market = market
        self.path = self.root / f"{market}.json"
        if not self.path.exists():
            self.path.write_text("{}")
        self.state = t.TradingState(market, self.path)
        self.state.load()
        self.data = Mock()
        self.data.wait_ready = AsyncMock(return_value=True)
        self.data.fetch_bars = AsyncMock(return_value=bars())
        self.data.recovery_symbols.return_value = ()
        self.data.oi_5m = AsyncMock(
            return_value=[{"sumOpenInterest": 200, "timestamp": 1798608000000}]
        )
        self.data.oi_history = AsyncMock(
            return_value=[
                {"sumOpenInterest": 150, "timestamp": 1798608000000} for _ in range(30)
            ]
        )
        self.data.precision.return_value = Decimal("0.001")
        if market == "AUTOA":
            strategy = t.AUTOA(self.data)
            executor = t.AshareExecutor()
        else:
            strategy = t.AUTOBN(self.data)
            executor = t.BinanceExecutor(self.gateway, self.data, Mock())
        self.engine = t.TradingEngine(
            strategy,
            executor,
            self.state,
            self.notifications,
            Mock(),
            Mock(),
        )

    def rows(self, kind):
        directory = self.root / "logs" / self.market.lower() / kind
        return [
            json.loads(line)
            for path in sorted(directory.glob("*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def report_rows(self):
        logs = self.root / "logs"
        count = rebuild_close_report(logs)
        reports = sorted(logs.glob("close_records_????.xlsx"))
        self.assertEqual(bool(reports), bool(count))
        result = []
        for path in reports:
            with closing(load_workbook(path, read_only=True)) as book:
                sheet = book["A股" if self.market == "AUTOA" else "币安期货"]
                columns, *rows = sheet.values
                result.extend(dict(zip(columns, row, strict=True)) for row in rows)
        return result

    def seed(self, position, symbol=BN):
        self.state.apply(t.StatePatch(positions=((symbol, position),)))

    async def process(self, symbol=BN, now=NOW, *, exit_only=False):
        return await self.engine.process_instrument(
            symbol, t.MarketContext(now, exit_only=exit_only)
        )

    async def flush(self):
        await self.state.history.flush()

    def pending_fill(self, kind, *, stage=None):
        original = held(entry_price=115 if kind == t.ActionKind.ADD else 100)
        self.seed(original)
        price = 100 if kind == t.ActionKind.ADD else 110
        ratio = 0.7 if stage else 1
        intent = t.TradeIntent(kind, BN, original, price, 10, ratio, stage)
        order = t.PreparedOrder(
            intent,
            1,
            price,
            original.entry_price,
            ratio=ratio,
            account_equity=1000,
            notional=100,
            client_order_id="at-late-fill",
        )
        self.state.remember_order(order, durable=True)
        self.state.save()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "100.2",
        }
        return order

    async def simulate_interrupted_receipt(self, kind, stage=None):
        self.long_observation()
        order = self.pending_fill(kind, stage=stage)
        journal = Path(self.state.order_journal_file)
        saved = {}

        async def capture(*_args):
            saved["snapshot"] = self.path.read_bytes()
            saved["journal"] = journal.read_bytes() if journal.exists() else b""
            return 0, 0

        self.gateway.position_amount.side_effect = capture
        with patch.object(
            t, "market_time", side_effect=lambda value=None: value or NOW
        ):
            self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.path.write_bytes(saved["snapshot"])
        journal.write_bytes(saved["journal"])
        self.gateway.position_amount.side_effect = None
        self.start()
        await self.flush()
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        return order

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
            order = await self.simulate_interrupted_receipt(t.ActionKind.ADD)
        self.gateway.query_order.side_effect = TimeoutError()
        self.gateway.position_amount.return_value = (2, 103)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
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
        order = await self.simulate_interrupted_receipt(t.ActionKind.ADD)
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
        order = await self.simulate_interrupted_receipt(
            t.ActionKind.CLOSE, stage="first"
        )
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.state.save()
        self.start()
        self.gateway.query_order.side_effect = t.BadRequestError("gone", -2013)
        self.gateway.confirm_no_exposure = AsyncMock(return_value=True)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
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
        order = await self.simulate_interrupted_receipt(
            t.ActionKind.CLOSE, stage="first"
        )
        self.gateway.query_order.side_effect = TimeoutError()
        self.gateway.position_amount.return_value = (0, 0)
        later = NOW + dt.timedelta(days=40)
        with patch.object(t, "market_time", side_effect=lambda now=None: now or later):
            self.assertEqual(await self.process(now=later), t.ScanOutcome.PROCESSED)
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
        order = await self.simulate_interrupted_receipt(t.ActionKind.ADD)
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
                self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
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
        order = await self.simulate_interrupted_receipt(
            t.ActionKind.CLOSE, stage="first"
        )
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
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
        order = self.pending_fill(t.ActionKind.ADD)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (1, 101)
        data = t.BinanceMarketData(self.gateway, Mock())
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
        self.assertEqual(new.strategy, (t.StrategyTag.N,))
        self.gateway.submit.assert_not_awaited()

    async def test_late_add_zero_remaining_records_fill_without_reviving_old_position(
        self,
    ):
        order = self.pending_fill(t.ActionKind.ADD)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (0, 0)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertEqual(
            (row["action"], row["dca_count"], row["remaining_quantity"]), ("ADD", 1, 0)
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.state.pending_symbols() or self.rows("market"))
        self.gateway.submit.assert_not_awaited()
        self.gateway.query_order.assert_awaited_once_with(BN, order.client_order_id)
        self.gateway.position_amount.assert_awaited_once_with(BN, "LONG")

    async def test_immediate_add_zero_remaining_does_not_create_close_or_extra_order(
        self,
    ):
        original = held(entry_price=115)
        self.seed(original)
        self.state.save()
        self.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": "115"}]
        )
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "100.2"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "99.8",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(
            (row["action"], row["dca_count"], row["remaining_quantity"]), ("ADD", 1, 0)
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.submit.assert_awaited_once()
        self.gateway.position_amount.assert_awaited_once()

    async def test_late_add_unknown_remaining_does_not_reverse_confirmed_flat(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.state.save()
        self.start()
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        self.assertNotIn(BN, self.state.snapshot().positions)
        [row] = self.rows("trades")
        self.assertIsNone(row["remaining_quantity"])
        self.assertEqual(row["execution_id"], order.client_order_id)
        self.assertEqual(row["dca_count"], 1)
        self.gateway.submit.assert_not_awaited()

    async def test_late_profit_cancel_cannot_undo_confirmed_flat(self):
        order = self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.start()
        await self.flush()
        self.assertNotIn(BN, self.state.snapshot().positions)
        [row] = self.rows("trades")
        self.assertEqual(
            (row["execution_id"], row["close_status"], row["tp_count"]),
            (order.client_order_id, "unknown", 1),
        )
        self.gateway.submit.assert_not_awaited()

    async def test_late_add_with_new_exposure_requires_recovery_not_old_identity(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (1, 101)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.require_position_recovery.assert_called_once_with(BN)
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": 101}]
        )
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertNotEqual(
            row["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertEqual(
            self.state.snapshot().positions[BN].strategy, (t.StrategyTag.N,)
        )
        self.gateway.submit.assert_not_awaited()

    async def test_active_add_unknown_remaining_preserves_position_and_identity(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        pos = self.state.snapshot().positions[BN]
        self.assertEqual(
            (pos.position_id, pos.dca_count), (order.intent.position.position_id, 1)
        )
        self.gateway.submit.assert_not_awaited()

    async def test_flat_journal_fault_isolated_from_pending_and_other_positions(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.seed(held(name="KEEP"), "KEEP")
        self.state.save()
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [
            t.AccountPositions(
                ({"symbol": "KEEP", "positionSide": "LONG", "entryPrice": 100},)
            ),
            None,
        ]
        self.data.universe.return_value = ()
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        self.gateway.query_order.assert_awaited_once_with(BN, order.client_order_id)
        self.assertEqual(self.data.fetch_bars.await_args.args[0], "KEEP")
        self.assertLess(self.state.snapshot().positions["KEEP"].take_profit, 125)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual(self.gateway.query_order.await_count, 2)
        self.assertEqual([x["symbol"] for x in self.rows("market")], ["KEEP", "KEEP"])
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.gateway.submit.assert_not_awaited()

    async def test_flat_journal_fault_does_not_manage_stale_position_again(self):
        self.seed(held())
        self.state.save()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [t.AccountPositions(()), None]
        self.data.universe.return_value = ()
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.data.fetch_bars.assert_not_awaited()
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.rows("market") or self.rows("trades"))
        self.gateway.submit.assert_not_awaited()

    async def test_simulation_journal_failure_never_publishes_an_uncommitted_fill(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        intent = t.TradeIntent(t.ActionKind.ADD, A, pos, 90, 10)
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertRaises(OSError),
        ):
            await self.engine.execute_action(intent, t.MarketContext(NOW))
        self.assertEqual(self.state.snapshot().positions[A], pos)
        await self.flush()
        self.start("AUTOA")
        self.assertEqual(self.state.snapshot().positions[A], pos)
        self.assertFalse(self.rows("trades") or self.state.pending_symbols())
        self.notifications.send.assert_not_awaited()

    async def test_late_fill_never_overwrites_a_different_active_position(self):
        order = self.pending_fill(t.ActionKind.ADD)
        newer = held(entry_price=104)
        self.seed(newer)
        self.state.save()
        self.gateway.position_amount.return_value = (1, 104)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertEqual(self.state.snapshot().positions[BN], newer)
        self.gateway.submit.assert_not_awaited()

    async def test_zero_remaining_add_survives_failed_resolution_and_unknown_recheck(
        self,
    ):
        order = self.pending_fill(t.ActionKind.ADD)
        append = self.state._append_order_event

        def fail_resolution(event):
            if event["type"] == "resolved":
                raise OSError("disk")
            append(event)

        with patch.object(
            self.state, "_append_order_event", side_effect=fail_resolution
        ):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        self.assertNotIn(BN, self.state.snapshot().positions)
        [trade] = self.rows("trades")
        self.assertEqual(trade["remaining_quantity"], 0)
        self.gateway.submit.assert_not_awaited()

    def long_observation(self):
        obs = t.Observation(
            name=BN,
            price=100,
            strategy=(t.StrategyTag.BZ,),
            timestamp=NOW.timestamp(),
            side=t.OrderSide.BUY,
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        return obs

    async def fail_first_resolution(self):
        append = self.state._append_order_event

        def fail(event):
            if event["type"] == "resolved":
                raise OSError("resolution unavailable")
            append(event)

        with patch.object(self.state, "_append_order_event", side_effect=fail):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        self.assertIsNotNone(self.state.pending_order(BN))
        self.start()

    async def test_failed_resolution_restores_cooldown_even_before_final_order_recheck(
        self,
    ):
        self.long_observation()
        order = self.pending_fill(t.ActionKind.CLOSE)
        await self.fail_first_resolution()
        expected = NOW.timestamp() + self.engine.strategy.REOPEN_COOLDOWN_SECONDS
        self.assertEqual(
            self.state.snapshot().observations[BN].earliest_open_timestamp, expected
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(hours=1)), t.ScanOutcome.PROCESSED
        )
        self.start()
        self.assertEqual(
            self.state.snapshot().observations[BN].earliest_open_timestamp, expected
        )
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["execution_id"], order.client_order_id)
        self.gateway.submit.assert_not_awaited()

    async def test_failed_resolution_keeps_first_add_average_when_recheck_has_no_amount(
        self,
    ):
        order = self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.side_effect = [(4, 103), None]
        await self.fail_first_resolution()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 103)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.dca_count, active.position_id),
            (103, 1, order.intent.position.position_id),
        )
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["average_price"], 103)

    async def test_failed_resolution_restores_partial_stop_while_order_is_pending(self):
        self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = (1, 100)
        await self.fail_first_resolution()
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        pos = self.state.snapshot().positions[BN]
        self.assertEqual((pos.stop_loss, pos.tp_count), (105, 1))
        self.gateway.submit.assert_not_awaited()

    async def test_flat_account_before_first_close_confirmation_still_applies_cooldown(
        self,
    ):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        obs = self.state.snapshot().observations[BN]
        self.assertTrue(obs.is_reopen_cooldown_active(NOW.timestamp()))
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )

    async def test_flat_account_with_only_pending_and_no_position_cannot_revive_add(
        self,
    ):
        pos = held()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, BN, pos, 92, 10),
            1,
            92,
            100,
            account_equity=1000,
            notional=92,
            client_order_id="at-only-pending",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = None
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], pos.position_id)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.submit.assert_not_awaited()

    async def test_pending_open_after_flat_snapshot_does_not_blindly_restore_exposure(
        self,
    ):
        obs = self.long_observation()
        pos = held()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
            1,
            100,
            100,
            account_equity=1000,
            notional=100,
            client_order_id="at-pending-open",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.state.save()
        self.start()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.require_position_recovery.assert_called_once_with(BN)
        self.gateway.submit.assert_not_awaited()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual((row["action"], row["position_id"]), ("OPEN", pos.position_id))

    async def test_backup_cannot_clear_a_different_position_after_old_order_ended(self):
        self.pending_fill(t.ActionKind.ADD)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        current = held(entry_price=123)
        self.seed(current)
        self.state.save()
        self.gateway.position_amount.return_value = (2, 123)
        await self.fail_first_resolution()
        self.assertEqual(self.state.snapshot().positions.get(BN), current)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN], current)
        self.gateway.submit.assert_not_awaited()

    async def test_confirmed_open_releases_only_a_unique_matching_recovery(self):
        for sides in (("LONG",), ("LONG", "SHORT")):
            with self.subTest(sides=sides):
                obs = self.long_observation()
                pos = held()
                self.state.apply(t.StatePatch(positions=((BN, None),)))
                order = t.PreparedOrder(
                    t.TradeIntent(t.ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
                    1,
                    100,
                    100,
                    account_equity=1000,
                    notional=100,
                    client_order_id=f"at-new-open-{len(sides)}",
                )
                self.state.remember_order(order, durable=True)
                self.state.save()
                self.start()
                data = t.BinanceMarketData(self.gateway, Mock())
                self.engine.strategy.data = data
                actual = [
                    {"symbol": BN, "positionSide": side, "entryPrice": 101}
                    for side in sides
                ]
                self.state.apply(
                    self.engine.strategy._positions_patch(
                        t.AccountPositions(tuple(actual)), self.state.snapshot(), NOW
                    )
                )
                self.assertIn(BN, data.recovery_symbols())
                self.gateway.query_order.return_value = {
                    "status": "FILLED",
                    "executedQty": "1",
                }
                self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
                self.assertEqual(
                    self.state.snapshot().positions[BN].position_id, pos.position_id
                )
                self.assertEqual(BN in data.recovery_symbols(), len(sides) > 1)
                self.gateway.position_amount.assert_not_awaited()
                self.gateway.submit.assert_not_awaited()

    async def test_opposite_exposure_is_not_cleared_by_pending_fill(self):
        self.pending_fill(t.ActionKind.ADD)
        data = t.BinanceMarketData(self.gateway, Mock())
        self.engine.strategy.data = data
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(
                    ({"symbol": BN, "positionSide": "SHORT", "entryPrice": 101},)
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.submit.assert_not_awaited()

    async def restart_with_recovered_short_order(self, kind):
        previous = await self.recover_short()
        original = self.state.snapshot().positions[BN]
        intent = t.TradeIntent(kind, BN, original, 109, 6)
        order = t.PreparedOrder(
            intent,
            1,
            109,
            102,
            account_equity=1000,
            notional=109,
            client_order_id="at-recovered-short",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        data = t.BinanceMarketData(self.gateway, Mock())
        data.fetch_bars = self.data.fetch_bars
        data.wait_ready = self.data.wait_ready
        self.engine.strategy.data = data
        self.engine.executor.market_data = data
        self.assertNotIn(BN, self.state.snapshot().positions)
        rows = [
            {
                "symbol": BN,
                "positionSide": "SHORT",
                "positionAmt": "-0.6",
                "entryPrice": "105",
            }
        ]
        self.gateway.positions = AsyncMock(return_value=rows)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(tuple(rows)), self.state.snapshot(), NOW
            )
        )
        self.gateway.query_order.return_value = {
            "status": "EXPIRED",
            "executedQty": "0.4",
            "avgPrice": "108.7",
        }
        self.gateway.position_amount.return_value = None
        return previous, data

    async def test_recovered_add_failed_lookup_does_not_use_preorder_cost(self):
        original, data = await self.restart_with_recovered_short_order(t.ActionKind.ADD)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            t.ScanOutcome.PROCESSED,
        )
        active = self.state.snapshot().positions[BN]
        self.assertEqual((active.entry_price, active.position_id), (105, original))
        self.gateway.submit.assert_not_awaited()
        self.gateway.positions.assert_awaited_once_with(BN)

    async def test_recovered_add_cancel_stays_in_recovery(self):
        previous, data = await self.restart_with_recovered_short_order(t.ActionKind.ADD)
        self.gateway.position_amount.side_effect = [asyncio.CancelledError(), None]
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.assertIn(BN, data.recovery_symbols())
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        self.assertEqual(await self.recover_short(), previous)
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.dca_count, active.take_profit), (102, 1, 99)
        )
        self.assertEqual(self.gateway.position_amount.await_count, 2)
        await self.flush()
        [check] = self.rows("market")
        self.assertEqual((check["intent"], check["exit_only"]), ("CLOSE", True))
        [trade] = self.rows("trades")
        self.assertEqual((trade["action"], trade["position_id"]), ("ADD", previous))
        self.gateway.submit.assert_not_awaited()

    async def test_recovered_partial_close_unknown_amount_preserves_orphan_id(self):
        previous, data = await self.restart_with_recovered_short_order(
            t.ActionKind.CLOSE
        )
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.assertFalse(self.state.pending_symbols())
        self.start()
        self.state.save()
        self.start()
        self.assertEqual(await self.recover_short(), previous)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual((trade["close_status"], trade["quantity"]), ("unknown", 0.4))
        self.gateway.submit.assert_not_awaited()

    async def test_orphan_close_verified_by_symbol_consumes_only_prior_direction(self):
        _, data = await self.restart_with_recovered_short_order(t.ActionKind.CLOSE)
        obs = self.long_observation().model_copy(
            update={"side": t.OrderSide.SELL, "strategy": (t.StrategyTag.BD,)}
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        await self.process()
        self.assertIn(BN, data.recovery_symbols())
        self.gateway.positions.return_value = []
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        # 原仓是 N 恢复仓，不是 BD 策略仓，沿用恢复仓的同向冷却。
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active(NOW.timestamp())
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_not_awaited()
        self.gateway.positions.assert_awaited_once_with(BN)

    async def test_symbol_check_of_positive_residual_ends_wait_even_if_cost_invalid(
        self,
    ):
        previous, data = await self.restart_with_recovered_short_order(
            t.ActionKind.CLOSE
        )
        await self.process()
        self.gateway.positions.return_value = [
            {"symbol": BN, "positionSide": "SHORT", "entryPrice": "0"}
        ]
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.start()
        self.assertNotIn(BN, self.state.snapshot().pending_holdings)
        self.assertEqual(
            self.state.snapshot().recovery_ids[BN, t.PositionSide.SHORT], previous
        )
        self.gateway.submit.assert_not_awaited()

    async def test_reconfirmed_open_preserves_more_recent_account_entry(self):
        obs = self.long_observation()
        pos = held()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
            1,
            100,
            100,
            client_order_id="at-retry-open",
            account_equity=1000,
            notional=100,
        )
        self.state.remember_order(order, durable=True)
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "101",
        }
        await self.fail_first_resolution()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": "101"},)
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.gateway.submit.assert_not_awaited()

    async def test_ended_close_does_not_attribute_other_exposure_to_old_fill(self):
        order = self.pending_fill(t.ActionKind.CLOSE)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (2, 77)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["position_id"], order.intent.position.position_id)
        self.assertEqual(
            (
                trade["average_price"],
                trade["remaining_quantity"],
                trade["close_status"],
            ),
            (None, None, "unknown"),
        )
        self.data.require_position_recovery.assert_called_once_with(BN)
        self.gateway.submit.assert_not_awaited()

    async def test_partial_expired_close_does_not_reverse_even_when_account_is_flat(
        self,
    ):
        self.seed(held())
        obs = t.Observation(
            name=BN,
            price=102,
            timestamp=NOW.timestamp() - 100,
            side=t.OrderSide.SELL,
            strategy=(t.StrategyTag.BD,),
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        self.data.fetch_bars.return_value = bars(99)
        self.data.bd_oi_windows = AsyncMock(return_value=(t.OIReading(80), (100,)))
        self.data.basis_rate = AsyncMock(return_value=0)
        self.gateway.position_amount.side_effect = [(3, 100), (0, 0)]
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "98.75"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {
            "status": "EXPIRED",
            "executedQty": "1",
            "origQty": "3",
            "avgPrice": "99",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.gateway.submit.assert_awaited_once()
        self.gateway.positions.assert_not_awaited()
        self.assertNotIn(BN, self.state.snapshot().positions)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual((trade["action"], trade["quantity"]), ("CLOSE", 1))

    async def test_bad_simulated_confirmation_does_not_consume_position_or_journal(
        self,
    ):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        before = self.path.read_bytes()
        self.assertTrue(
            await self.engine.execute_action(
                t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
            )
        )
        journal = Path(self.state.order_journal_file)
        entry = json.loads(journal.read_bytes())
        entry["trade"]["confirmed_time"] = "bad"
        journal.write_bytes(json.dumps(entry).encode() + b"\n")
        damaged = journal.read_bytes()
        restored = t.TradingState("AUTOA", self.path)
        with self.assertLogs(level="ERROR"), self.assertRaises(ValueError):
            restored.load()
        restored.save()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(journal.read_bytes(), damaged)
        self.assertFalse(self.rows("trades"))

    async def test_simulation_close_error_after_sync_is_not_another_sell(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        journal = Path(self.state.order_journal_file)

        @contextmanager
        def fail_at_close(*args, **kwargs):
            with open(*args, **kwargs) as stream:
                yield stream
            raise OSError("after sync")

        with (
            patch.object(t, "open", create=True, side_effect=fail_at_close),
            self.assertLogs(level="ERROR"),
        ):
            self.assertTrue(
                await self.engine.execute_action(
                    t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10),
                    t.MarketContext(NOW),
                )
            )
        self.assertTrue(journal.exists())
        self.assertNotIn(A, self.state.snapshot().positions)
        self.start("AUTOA")
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual((row["action"], row["quantity"]), ("CLOSE", 100))

    async def test_previous_month_complete_tail_is_published_before_deduplication(self):
        order = self.pending_fill(t.ActionKind.CLOSE)
        with patch.object(t, "market_time", side_effect=lambda n=None: n or NOW):
            self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("trades")
        source = self.state.history.root / "trades" / "2026-12.jsonl"
        raw = source.read_bytes()
        source.write_bytes(raw[:-1])
        self.state.history.enqueue_trade(
            dict(
                row,
                confirmed_time=(NOW + dt.timedelta(days=40)).isoformat(),
                signal_time=NOW.isoformat(),
            )
        )
        await self.flush()
        [projected] = self.report_rows()
        self.assertEqual(projected["订单编号"], order.client_order_id)
        self.assertEqual(source.read_bytes(), raw)
        self.assertEqual(self.rows("trades"), [row])

    async def test_interrupted_partial_take_profit_preserves_reconciled_cost(self):
        order = await self.simulate_interrupted_receipt(
            t.ActionKind.CLOSE, stage="first"
        )
        snapshot = t.AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": 102},)
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.gateway.position_amount.return_value = (1, 102)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        pos = self.state.snapshot().positions[BN]
        self.assertEqual(
            (pos.entry_price, pos.tp_count, pos.position_id),
            (102, 1, order.intent.position.position_id),
        )
        [row] = self.rows("trades")
        self.assertEqual(
            (
                row["entry_price"],
                row["before"]["entry_price"],
                row["close_entry_price"],
            ),
            (102, 100, 100),
        )
        self.gateway.submit.assert_not_awaited()

    async def test_corrupt_simulated_fill_cannot_change_or_compact_state(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        before = self.path.read_bytes()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        journal = Path(self.state.order_journal_file)
        original = json.loads(journal.read_bytes())
        for field, value in (
            ("confirmed_time", "2026-12-31"),
            ("quantity", None),
            ("position_id", ""),
            ("strategy_quantity", -2),
            ("action", "ADD"),
            ("fill_price", 0),
            ("position_side", "SHORT"),
            ("order_close_ratio", None),
        ):
            with self.subTest(field=field):
                event = original | {"trade": original["trade"] | {field: value}}
                data = json.dumps(event).encode() + b"\n"
                journal.write_bytes(data)
                state = t.TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(journal.read_bytes(), data)
                self.assertFalse(state.history.unwritten)

    async def test_both_journal_writes_fail_after_zero_add_snapshot_saves_actual_state(
        self,
    ):
        order = self.pending_fill(t.ActionKind.ADD)
        append = self.state._append_order_event

        def write(event):
            if event["type"] in ("resolved", "pending"):
                raise OSError("disk after receipt")
            append(event)

        with (
            patch.object(self.state, "_append_order_event", side_effect=write),
            self.assertLogs(level="ERROR"),
        ):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        await self.flush()
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["remaining_quantity"], 0)
        self.assertFalse(
            self.state.pending_symbols() or self.state.snapshot().positions
        )
        self.gateway.submit.assert_not_awaited()

    async def test_pending_open_first_reconciliation_preserves_account_cost(self):
        obs = self.long_observation()
        pos = held()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
            1,
            100,
            100,
            account_equity=1000,
            notional=100,
            client_order_id="at-cost",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.engine.strategy.data = t.BinanceMarketData(self.gateway, Mock())
        snap = t.AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": "101"},)
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snap, self.state.snapshot(), NOW)
        )
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "100.7",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        [trade] = self.rows("trades")
        self.assertEqual(
            (trade["signal_price"], trade["fill_price"], trade["entry_price"]),
            (100, 100.7, 101),
        )
        self.gateway.position_amount.assert_not_awaited()
        self.gateway.submit.assert_not_awaited()

    async def test_orphan_short_id_cannot_clear_new_long_during_account_retry(self):
        old = await self.recover_short()
        self.start()
        obs = self.long_observation()
        pos = held()
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "100"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertTrue(
            await self.engine.execute_action(
                t.TradeIntent(t.ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
                t.MarketContext(NOW),
            )
        )
        self.start()
        self.assertNotEqual(old, pos.position_id)
        snapshot = t.AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": 101},)
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.assertEqual(
            self.state.snapshot().positions[BN].position_id, pos.position_id
        )
        self.assertNotIn((BN, t.PositionSide.SHORT), self.state.snapshot().recovery_ids)
        self.start()
        self.assertEqual(
            self.state.snapshot().positions[BN].position_id, pos.position_id
        )
        self.gateway.submit.assert_awaited_once()

    async def test_confirmed_profit_then_cancel_then_flat_enforces_cooldown(self):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.start()
        self.state.save()
        self.start()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = t.AccountPositions(())
        now = NOW + dt.timedelta(minutes=4)
        _, update = await self.engine.strategy.prepare_cycle(now, self.state.snapshot())
        self.state.apply(update)
        self.start()
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active((now + dt.timedelta(minutes=5)).timestamp())
        )
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)
        self.gateway.submit.assert_not_awaited()

    async def test_failed_resolution_after_unknown_close_applies_cooldown_when_flat(
        self,
    ):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE)
        self.gateway.position_amount.return_value = None
        await self.fail_first_resolution()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = t.AccountPositions(())
        _, update = await self.engine.strategy.prepare_cycle(NOW, self.state.snapshot())
        self.state.apply(update)
        self.start()
        self.gateway.position_amount.return_value = (0, 0)
        await self.process(now=NOW + dt.timedelta(minutes=1))
        self.start()
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active((NOW + dt.timedelta(minutes=5)).timestamp())
        )
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )
        self.gateway.submit.assert_not_awaited()

    async def test_verified_residual_ends_deferred_close_not_future_manual_flat(self):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [
            t.AccountPositions(
                ({"symbol": BN, "positionSide": "LONG", "entryPrice": 100},)
            ),
            t.AccountPositions(()),
        ]
        for i in [1, 2]:
            _, update = await self.engine.strategy.prepare_cycle(
                NOW + dt.timedelta(minutes=i), self.state.snapshot()
            )
            self.state.apply(update)
        self.assertFalse(self.state.snapshot().positions)
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )

    async def test_simulated_snapshot_pending_validation_is_as_strict_as_replay(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        self.state.save()
        saved = json.loads(self.path.read_bytes())
        for invalid in ("invalid", "2026-12-31"):
            with self.subTest(invalid=invalid):
                saved["UNWRITTEN_TRADES"][0]["confirmed_time"] = invalid
                data = json.dumps(saved).encode()
                self.path.write_bytes(data)
                restored = t.TradingState("AUTOA", self.path)
                if invalid == "invalid":
                    with self.assertLogs(level="ERROR"), self.assertRaises(ValueError):
                        restored.load()
                else:
                    with self.assertRaises(ValueError):
                        restored.load()
                restored.save()
                self.assertEqual(self.path.read_bytes(), data)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_close_rejects_bad_report_data_in_journal_and_snapshot(
        self,
    ):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        original = self.path.read_bytes()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        journal = Path(self.state.order_journal_file)
        event = json.loads(journal.read_bytes())
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        trade = event["trade"]
        for field, value in (
            ("close_entry_price", 80),
            ("entry_price", 80),
            ("name", None),
            ("name", " "),
            ("before", []),
            ("before", None),
            ("name", "坏\x00名称"),
            ("execution_id", " "),
            ("close_reason", "\x00"),
            ("basis_rate", "x" * 32768),
            ("name", "x" * 32767),
            ("before", trade["before"] | {"entry_price": 80}),
            ("before", trade["before"] | {"strategy": 4}),
            ("close_reason", {}),
            ("order_quantity", 200),
            ("order_close_ratio", 0.5),
            ("close_status", "partial"),
        ):
            damaged = trade | {field: value}
            for source in ("snapshot", "journal"):
                with self.subTest(field=field, source=source, sample=str(value)[:30]):
                    if source == "snapshot":
                        saved = json.dumps(
                            snapshot | {"UNWRITTEN_TRADES": [damaged]}
                        ).encode()
                        line = b""
                    else:
                        saved = original
                        line = json.dumps(event | {"trade": damaged}).encode() + b"\n"
                    self.path.write_bytes(saved)
                    journal.write_bytes(line)
                    restored = t.TradingState("AUTOA", self.path)
                    with self.assertRaises(ValueError):
                        restored.load()
                    restored.save()
                    self.assertEqual(self.path.read_bytes(), saved)
                    self.assertEqual(journal.read_bytes(), line)
                    self.assertFalse(restored.history.unwritten)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_close_replay_requires_original_cost_and_cooldown(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        saved = self.path.read_bytes()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        journal = Path(self.state.order_journal_file)
        raw = journal.read_bytes()
        event = json.loads(raw)
        prior = event["trade"]["before"]
        changed_cost = event["trade"] | {
            "before": prior | {"entry_price": 80},
            "entry_price": 80,
            "close_entry_price": 80,
        }
        obs = event["observation"]
        for delta in (
            {"trade": changed_cost},
            {"observation": None},
            {"observation": obs | {"reopen_pending_date": None}},
            {"observation": obs | {"reopen_pending_date": "2026-12-29"}},
            {"observation": obs | {"strategy": ["BZ", "N"]}},
        ):
            with self.subTest(change=delta):
                invalid = json.dumps(event | delta).encode() + b"\n"
                journal.write_bytes(invalid)
                state = t.TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), saved)
                self.assertEqual(journal.read_bytes(), invalid)
                self.assertFalse(state.history.unwritten)
        journal.write_bytes(raw)
        self.start("AUTOA")
        self.assertEqual(
            self.state.snapshot().observations[A].reopen_pending_date, "2026-12-30"
        )
        await self.flush()
        self.assertEqual(self.report_rows()[0]["平仓盈亏(USDT/CNY)"], -1000)

    async def test_simulated_close_for_different_id_cannot_delete_saved_position(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        saved = self.path.read_bytes()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        journal = Path(self.state.order_journal_file)
        event = json.loads(journal.read_bytes())
        event["trade"]["position_id"] = "p2"
        data = json.dumps(event).encode() + b"\n"
        journal.write_bytes(data)
        restored = t.TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            restored.load()
        restored.save()
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertEqual(journal.read_bytes(), data)
        self.assertFalse(restored.history.unwritten)

    async def test_unknown_add_cost_blocks_more_adds_until_verified_after_restart(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        data = t.BinanceMarketData(self.gateway, Mock())
        data.cache.bootstrap_attempted = True
        data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        data.end_slot = AsyncMock()
        data.wait_ready = self.data.wait_ready
        data.fetch_bars = self.data.fetch_bars
        data.oi_5m = self.data.oi_5m
        data.precision = self.data.precision
        self.engine.strategy.data = self.engine.executor.market_data = data
        self.gateway.position_snapshot = AsyncMock(
            side_effect=[
                TimeoutError(),
                t.AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": "0"},)
                ),
                t.AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": "103"},)
                ),
            ]
        )
        self.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": "103"}]
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "100"}, {"leverage": 5}]
        )
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.submit.return_value = {"status": "REJECTED"}
        for i in range(1, 5):
            await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=i))
            active = self.state.snapshot().positions[BN]
            self.assertEqual(
                (active.position_id, active.dca_count),
                (order.intent.position.position_id, 1),
            )
            self.gateway.submit.assert_not_awaited()
            self.gateway.positions.assert_not_awaited()
        self.assertEqual(active.entry_price, 103)
        self.assertLessEqual(active.take_profit, 108)
        self.assertEqual(self.gateway.position_snapshot.await_count, 3)
        self.assertTrue(self.rows("market")[0]["exit_only"])

    async def test_unknown_add_cost_preserves_price_and_oi_exits(self):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.oi_5m.return_value = [{"sumOpenInterest": "80"}]
        for price, reason in ((85, "初始止损"), (100, "OI止损")):
            with self.subTest(price=price):
                decision = await self.engine.strategy.manage_position(
                    BN, bars(price), self.state.snapshot(), t.MarketContext(NOW)
                )
                self.assertEqual(decision.intent.position.close_reason, reason)
                self.assertEqual(decision.intent.kind, t.ActionKind.CLOSE)
                self.assertTrue(decision.inputs.exit_only)
        self.gateway.submit.assert_not_awaited()

    async def test_cost_repair_uses_fill_atr_once_even_after_failed_resolution(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = (2, 0)
        await self.fail_first_resolution()
        self.state.save()
        self.start()
        self.gateway.position_amount.return_value = (2, 103)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.take_profit, active.dca_count), (103, 108, 1)
        )
        self.assertEqual(active.position_id, order.intent.position.position_id)
        decision = await self.engine.strategy.manage_position(
            BN, bars(100), self.state.snapshot(), t.MarketContext(NOW)
        )
        self.assertFalse(decision.inputs.exit_only)
        await self.flush()
        [first] = self.rows("trades")
        self.assertIsNone(first["average_price"])
        self.gateway.submit.assert_not_awaited()

    async def test_unknown_cost_preserves_short_rails_until_verified_and_replayed(self):
        pos = held(
            position_side=t.PositionSide.SHORT,
            strategy=(t.StrategyTag.BD,),
            take_profit=75,
            stop_loss=125,
            stop_atr_sign=1,
            guard=None,
        )
        self.seed(pos)
        self.long_observation()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, BN, pos, 111, 6),
            1,
            111,
            100,
            account_equity=1000,
            notional=111,
            client_order_id="at-short-add",
        )
        self.state.remember_order(order, durable=True)
        self.state.save()
        self.gateway.position_amount.return_value = None
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.state.save()
        self.start()
        snapshot = self.state.snapshot()
        self.assertEqual(snapshot.positions[BN].take_profit, 75)
        strategy = self.engine.strategy
        strategy.check_side = AsyncMock()
        context = t.MarketContext(NOW)
        self.assertIsNone(
            (await strategy.reversal_signal(BN, bars(101), snapshot, context)).intent
        )
        strategy.check_side.assert_not_awaited()
        self.assertIsNone(
            (await strategy.manage_position(BN, bars(95), snapshot, context)).intent
        )
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = t.AccountPositions(
            ({"symbol": BN, "positionSide": "SHORT", "entryPrice": "105"},)
        )
        _, patch = await strategy.prepare_cycle(NOW, snapshot)
        self.state.apply(patch)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.take_profit, active.entry_price, active.dca_count), (102, 105, 1)
        )
        self.assertEqual(active.position_id, pos.position_id)
        self.gateway.submit.assert_not_awaited()

    async def test_confirmed_residual_cancels_deferred_cooldown_durably(self):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        for minute, rows in enumerate(
            [({"symbol": BN, "positionSide": "LONG", "entryPrice": 100},), ()]
        ):
            self.start()
            self.data.bootstrap = AsyncMock()
            self.data.positions_snapshot.return_value = t.AccountPositions(rows)
            _, update = await self.engine.strategy.prepare_cycle(
                NOW + dt.timedelta(minutes=minute + 1), self.state.snapshot()
            )
            self.state.apply(update)
        self.start()
        self.assertFalse(self.state.snapshot().positions)
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )
        self.gateway.submit.assert_not_awaited()

    async def test_pending_only_close_waits_for_account_without_recreating_exposure(
        self,
    ):
        self.long_observation()
        self.state.save()
        pos = held()
        self.state.remember_order(
            t.PreparedOrder(
                t.TradeIntent(t.ActionKind.CLOSE, BN, pos, 84, 10),
                1,
                84,
                100,
                client_order_id="at-orphan",
            ),
            durable=True,
        )
        self.start()
        self.gateway.position_amount.return_value = None
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.state.save()
        self.start()
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )
        self.assertFalse(self.state.can_increase(BN))
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [
            t.AccountPositions((), frozenset({BN})),
            t.AccountPositions(()),
        ]
        for index in (1, 2):
            _, update = await self.engine.strategy.prepare_cycle(
                NOW + dt.timedelta(minutes=index), self.state.snapshot()
            )
            self.state.apply(update)
            self.assertEqual(self.state.can_increase(BN), index == 2)
        self.start()
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active(NOW.timestamp() + 300)
        )
        self.gateway.submit.assert_not_awaited()

    async def test_confirmed_close_cooldown_when_absence_resolves_backup(self):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE)
        self.gateway.position_amount.return_value = None
        await self.fail_first_resolution()
        self.gateway.query_order.side_effect = t.BadRequestError("missing", -2013)
        self.gateway.confirm_no_exposure = AsyncMock(return_value=True)
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active(NOW.timestamp())
        )
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)
        self.gateway.submit.assert_not_awaited()

    async def test_delayed_short_close_removes_only_matching_observation(self):
        for observed in (t.OrderSide.SELL, t.OrderSide.BUY):
            with self.subTest(observed=observed):
                pos = held(
                    position_side=t.PositionSide.SHORT,
                    strategy=(t.StrategyTag.BD,),
                    stop_loss=125,
                    take_profit=75,
                    stop_atr_sign=1,
                )
                self.seed(pos)
                obs = self.long_observation()
                if observed == t.OrderSide.SELL:
                    obs = obs.model_copy(
                        update={"side": observed, "strategy": (t.StrategyTag.BD,)}
                    )
                    self.state.apply(t.StatePatch(observations=((BN, obs),)))
                self.state.remember_order(
                    t.PreparedOrder(
                        t.TradeIntent(t.ActionKind.CLOSE, BN, pos, 126, 10),
                        1,
                        126,
                        100,
                        client_order_id=f"at-bd-{observed.value}",
                    ),
                    durable=True,
                )
                self.state.save()
                self.gateway.position_amount.return_value = None
                self.gateway.query_order.return_value = {
                    "status": "FILLED",
                    "executedQty": "1",
                }
                self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
                self.start()
                self.data.refresh = AsyncMock(return_value=True)
                self.data.positions_snapshot.return_value = t.AccountPositions(())
                _, update = await self.engine.strategy.refresh_universe(
                    NOW, self.state.snapshot()
                )
                self.state.apply(update)
                self.start()
                self.assertEqual(
                    self.state.snapshot().observations.get(BN),
                    obs if observed == t.OrderSide.BUY else None,
                )
                self.gateway.submit.assert_not_awaited()

    async def test_receipt_verified_residual_before_lookup_failure_cannot_cool_later_flat(
        self,
    ):
        await self.simulate_interrupted_receipt(t.ActionKind.CLOSE, stage="first")
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(
                    (
                        {
                            "symbol": BN,
                            "positionSide": "LONG",
                            "entryPrice": "103",
                            "positionAmt": "2",
                        },
                    )
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.start()
        self.state.save()
        self.start()
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().pending_holdings)
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 103)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )
        self.gateway.submit.assert_not_awaited()

    async def test_pending_open_keeps_matched_entry_across_another_restart(self):
        pos = held()
        order = t.PreparedOrder(
            t.TradeIntent(
                t.ActionKind.OPEN, BN, pos, 100, 10, observation=self.long_observation()
            ),
            1,
            100,
            100,
            account_equity=1000,
            notional=100,
            client_order_id="at-twice",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.engine.strategy.data = t.BinanceMarketData(self.gateway, Mock())
        snap = t.AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": "101"},)
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snap, self.state.snapshot(), NOW)
        )
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        self.start()
        self.state.save()
        self.start()
        self.assertFalse(self.state.snapshot().positions)
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.gateway.position_amount.assert_not_awaited()
        self.gateway.submit.assert_not_awaited()

    async def test_later_profit_target_supersedes_unknown_add_cost_repair(self):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(126)
        self.gateway.position_amount.side_effect = [(10, 103), (3, 103)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        after = self.state.snapshot().positions[BN]
        self.assertEqual(
            (after.tp_count, after.entry_price, after.stop_loss), (1, 103, 114.5)
        )
        self.assertAlmostEqual(after.take_profit, 132.3)
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": 103},)
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.assertEqual(self.state.snapshot().positions[BN], after)
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(self.gateway.submit.await_args.args[1], "SELL")

    async def test_late_unknown_cost_never_replaces_newer_profit_target(self):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(126)
        self.gateway.position_amount.side_effect = [(10, 0), None]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": 103},)
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.start()
        after = self.state.snapshot().positions[BN]
        self.assertAlmostEqual(after.take_profit, 132.3)
        self.assertEqual(
            (after.tp_count, after.entry_price, after.dca_count), (1, 103, 1)
        )
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_awaited_once()

    async def test_simulation_conflicting_execution_id_does_not_compact_snapshot(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        self.state.save()
        data = json.loads(self.path.read_bytes())
        rows = data["UNWRITTEN_TRADES"]
        rows.append(rows[0] | {"position_id": "another"})
        invalid = json.dumps(data).encode()
        self.path.write_bytes(invalid)
        state = t.TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(self.path.read_bytes(), invalid)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_full_close_must_account_for_all_shares(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.CLOSE, A, pos, 90, 10), t.MarketContext(NOW)
        )
        journal = Path(self.state.order_journal_file)
        event = json.loads(journal.read_bytes())
        event["trade"].update(order_quantity=1, quantity=1, strategy_quantity=1)
        invalid = json.dumps(event).encode() + b"\n"
        journal.write_bytes(invalid)
        state = t.TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(journal.read_bytes(), invalid)
        self.assertFalse(state.history.unwritten)

    async def test_open_recheck_does_not_replace_valid_cost_with_bad_data(self):
        pos = held()
        self.state.remember_order(
            t.PreparedOrder(
                t.TradeIntent(
                    t.ActionKind.OPEN,
                    BN,
                    pos,
                    100,
                    10,
                    observation=self.long_observation(),
                ),
                1,
                100,
                100,
                account_equity=1000,
                notional=100,
                client_order_id="at-cost-recheck",
            ),
            durable=True,
        )
        self.start()
        for entry in (101, 0):
            snapshot = t.AccountPositions(
                (
                    {
                        "symbol": BN,
                        "positionSide": "LONG",
                        "positionAmt": "2",
                        "entryPrice": entry,
                    },
                )
            )
            self.state.apply(
                self.engine.strategy._positions_patch(
                    snapshot, self.state.snapshot(), NOW
                )
            )
            self.start()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        await self.process()
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.gateway.submit.assert_not_awaited()

    async def test_add_receipt_reuses_verified_cost_only_for_unchanged_residual(self):
        await self.simulate_interrupted_receipt(t.ActionKind.ADD)
        snapshot = t.AccountPositions(
            (
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "positionAmt": "2",
                    "entryPrice": 103,
                },
            )
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.state.save()
        saved = self.path.read_bytes()
        for size, can_add in [(2, True), (3, False)]:
            with self.subTest(size=size):
                self.path.write_bytes(saved)
                self.start()
                self.gateway.position_amount.return_value = (size, 0)
                await self.process()
                self.start()
                active = self.state.snapshot().positions[BN]
                self.assertEqual(self.state.can_increase(BN), can_add)
                self.assertEqual(active.dca_count, 1)
                if can_add:
                    self.assertEqual(
                        (active.entry_price, active.take_profit), (103, 108)
                    )
                self.state.save()
        self.gateway.submit.assert_not_awaited()

    def apply_live_holding(self, quantity, entry):
        row = {
            "symbol": BN,
            "positionSide": "LONG",
            "positionAmt": quantity,
            "entryPrice": entry,
        }
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions((row,)), self.state.snapshot(), NOW
            )
        )

    async def test_archive_projection_cannot_set_account_evidence(self):
        self.pending_fill(t.ActionKind.ADD)
        project = self.engine._trade_event

        def without_size(*args):
            record = project(*args)
            record.pop("remaining_quantity")
            return record

        self.gateway.position_amount.side_effect = [(2, 103), (3, 0)]
        with patch.object(self.engine, "_trade_event", side_effect=without_size):
            await self.fail_first_resolution()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 1)
        self.gateway.submit.assert_not_awaited()

    async def test_retry_uses_last_verified_size_not_first_archived_fill(self):
        order = self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.side_effect = [(2, 103), (3, 101), (2, 0)]
        await self.fail_first_resolution()
        await self.fail_first_resolution()
        self.state.save()
        self.start()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        position = self.state.snapshot().positions[BN]
        self.assertEqual(
            (position.position_id, position.dca_count),
            (order.intent.position.position_id, 1),
        )
        decision = await self.engine.strategy.manage_position(
            BN, bars(90.5), self.state.snapshot(), t.MarketContext(NOW)
        )
        self.assertTrue(decision.inputs.exit_only)
        self.assertIsNone(decision.intent)
        self.apply_live_holding(2, 99)
        self.start()
        self.assertTrue(self.state.can_increase(BN))
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 99)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(
            (trade["remaining_quantity"], trade["average_price"], trade["dca_count"]),
            (2, 103, 1),
        )
        self.gateway.submit.assert_not_awaited()

    async def test_account_size_change_after_backup_blocks_stale_cost_even_on_rejection(
        self,
    ):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = (2, 103)
        await self.fail_first_resolution()
        self.apply_live_holding(2, 0)
        self.start()
        self.assertIsNone(self.state.snapshot().positions[BN].pending_cost)
        self.apply_live_holding(3, 0)
        self.start()
        self.gateway.query_order.return_value = {
            "status": "EXPIRED",
            "executedQty": "0",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.assertFalse(self.state.pending_symbols())
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 1)
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)
        self.gateway.submit.assert_not_awaited()

    async def test_changed_residual_does_not_apply_stale_first_profit_protection(self):
        await self.simulate_interrupted_receipt(t.ActionKind.CLOSE, stage="first")
        self.apply_live_holding(2, 101)
        self.start()
        self.gateway.position_amount.return_value = (3, 0)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        position = self.state.snapshot().positions[BN]
        self.assertFalse(self.state.can_increase(BN))
        self.assertEqual(
            (position.stop_loss, position.tp_count, position.take_profit),
            (85, 1, 115.5),
        )
        self.assertNotIn(BN, self.state.snapshot().pending_holdings)
        self.apply_live_holding(3, 96)
        self.start()
        position = self.state.snapshot().positions[BN]
        self.assertEqual(
            (position.entry_price, position.stop_loss, position.tp_count), (96, 103, 1)
        )
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_changed_residual_with_valid_cost_uses_new_cost_before_first_profit(
        self,
    ):
        await self.simulate_interrupted_receipt(t.ActionKind.CLOSE, stage="first")
        self.apply_live_holding(2, 101)
        self.start()
        self.gateway.position_amount.return_value = (3, 96)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        position = self.state.snapshot().positions[BN]
        self.assertEqual(
            (position.entry_price, position.stop_loss, position.tp_count), (96, 103, 1)
        )
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_changed_size_waits_for_cost_after_open_resolution_failure(self):
        intent = t.TradeIntent(
            t.ActionKind.OPEN, BN, held(), 100, 10, observation=self.long_observation()
        )
        order = t.PreparedOrder(
            intent,
            1,
            100,
            100,
            account_equity=1000,
            notional=100,
            client_order_id="at-open-backup",
        )
        self.state.remember_order(order, durable=True)
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        await self.fail_first_resolution()
        self.apply_live_holding(2, 101)
        self.start()
        self.apply_live_holding(3, 0)
        self.start()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.apply_live_holding(3, 97)
        self.start()
        self.assertTrue(self.state.can_increase(BN))
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 97)
        self.gateway.submit.assert_not_awaited()

    async def test_close_known_cost_survives_unknown_residual_after_pending_add(self):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(80)
        self.gateway.position_amount.side_effect = [(10, 103), None]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "5"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual((active.entry_price, active.take_profit), (103, 108))
        self.assertFalse(self.state.can_increase(BN))
        self.gateway.submit.assert_awaited_once()

    async def test_cost_wait_does_not_skip_missing_oi_stop_repair(self):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        active = self.state.snapshot().positions[BN]
        self.seed(active.model_copy(update={"guard": None}))
        self.data.oi_5m.return_value = [{"sumOpenInterest": "80"}]
        decision = await self.engine.strategy.manage_position(
            BN, bars(100), self.state.snapshot(), t.MarketContext(NOW)
        )
        self.assertTrue(decision.inputs.exit_only)
        self.assertEqual(decision.intent.position.close_reason, "OI止损")
        self.gateway.submit.assert_not_awaited()

    async def test_simulated_position_must_match_add_fill_before_replay(self):
        self.start("AUTOA")
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        self.seed(pos, A)
        self.state.save()
        await self.engine.execute_action(
            t.TradeIntent(t.ActionKind.ADD, A, pos, 90, 10), t.MarketContext(NOW)
        )
        journal = Path(self.state.order_journal_file)
        original = json.loads(journal.read_bytes())
        for key, value in (
            ("entry_price", 2345),
            ("strategy", []),
            ("position_side", "SHORT"),
            ("stop_loss", 1),
        ):
            with self.subTest(key=key):
                event = original | {"position": original["position"] | {key: value}}
                invalid = json.dumps(event).encode() + b"\n"
                journal.write_bytes(invalid)
                state = t.TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(journal.read_bytes(), invalid)
                self.assertFalse(state.history.unwritten)

    async def test_pending_order_keeps_submit_time_guards_over_older_snapshot(self):
        for kind in (t.ActionKind.ADD, t.ActionKind.CLOSE):
            with self.subTest(kind=kind):
                original = held(
                    entry_price=115 if kind == t.ActionKind.ADD else 100, tp_count=1
                )
                self.seed(original)
                self.state.save()
                tighter = original.model_copy(
                    update={
                        "stop_loss": 96,
                        "take_profit": 120,
                        "guard": t.OIStop(open_interest=179),
                    }
                )
                self.seed(tighter)
                intent = (
                    t.TradeIntent(kind, BN, tighter, 100, 10)
                    if kind == t.ActionKind.ADD
                    else t.TradeIntent(
                        kind,
                        BN,
                        tighter.model_copy(update={"close_reason": "止盈"}),
                        120,
                        10,
                        0.7,
                        "regular",
                    )
                )
                self.state.remember_order(
                    t.PreparedOrder(
                        intent,
                        1,
                        intent.price,
                        tighter.entry_price,
                        ratio=intent.ratio,
                        account_equity=1000,
                        notional=100,
                        client_order_id=f"at-guard-{kind.value}",
                    ),
                    durable=True,
                )
                self.start()
                self.gateway.position_amount.return_value = (2, 103)
                self.gateway.query_order.return_value = {
                    "status": "FILLED",
                    "executedQty": "1",
                }
                self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
                self.start()
                active = self.state.snapshot().positions[BN]
                self.assertEqual(
                    (active.stop_loss, active.guard.open_interest), (96, 179)
                )
                self.assertEqual(active.position_id, tighter.position_id)
                self.gateway.submit.assert_not_awaited()

    async def test_open_recheck_changed_quantity_waits_for_current_average(self):
        pos = held()
        self.state.remember_order(
            t.PreparedOrder(
                t.TradeIntent(
                    t.ActionKind.OPEN,
                    BN,
                    pos,
                    100,
                    10,
                    observation=self.long_observation(),
                ),
                1,
                100,
                100,
                account_equity=1000,
                notional=100,
                client_order_id="at-new-amount",
            ),
            durable=True,
        )
        self.start()
        for entry, amount in [(101, 2), (0, 3)]:
            snapshot = t.AccountPositions(
                (
                    {
                        "symbol": BN,
                        "positionSide": "LONG",
                        "positionAmt": amount,
                        "entryPrice": entry,
                    },
                )
            )
            self.state.apply(
                self.engine.strategy._positions_patch(
                    snapshot, self.state.snapshot(), NOW
                )
            )
            self.start()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        await self.process()
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        snapshot = t.AccountPositions(
            (
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "positionAmt": 3,
                    "entryPrice": 102,
                },
            )
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 102)
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_orphan_confirmed_first_profit_restores_protected_position_after_account_proof(
        self,
    ):
        previous = await self.recover_short()
        pos = self.state.snapshot().positions[BN]
        intent = t.TradeIntent(t.ActionKind.CLOSE, BN, pos, 95, 10, 0.7, "first")
        self.state.remember_order(
            t.PreparedOrder(
                intent, 0.7, 95, 102, ratio=0.7, client_order_id="at-tp-orphan"
            ),
            durable=True,
        )
        self.start()
        row = {
            "symbol": BN,
            "positionSide": "SHORT",
            "positionAmt": "-0.3",
            "entryPrice": 102,
        }
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions((row,)), self.state.snapshot(), NOW
            )
        )
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "0.7",
            "avgPrice": "95",
        }
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.state.save()
        self.start()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions((row,)), self.state.snapshot(), NOW
            )
        )
        if BN not in self.state.snapshot().positions:
            await self.recover_short()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.position_id, active.tp_count, active.stop_loss, active.take_profit),
            (previous, 1, 98.5, 90.25),
        )
        self.start()
        decision = await self.engine.strategy.manage_position(
            BN, bars(100), self.state.snapshot(), t.MarketContext(NOW)
        )
        self.assertEqual(decision.intent.position.close_reason, "止盈后价格止损")
        self.gateway.submit.assert_not_awaited()
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)

    async def test_orphan_profit_protection_also_survives_direct_symbol_recovery(self):
        previous = await self.recover_short()
        pos = self.state.snapshot().positions[BN]
        intent = t.TradeIntent(t.ActionKind.CLOSE, BN, pos, 95, 10, 0.7, "first")
        self.state.remember_order(
            t.PreparedOrder(
                intent, 0.7, 95, 102, ratio=0.7, client_order_id="at-tp-by-symbol"
            ),
            durable=True,
        )
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "0.7",
        }
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[
                {
                    "symbol": BN,
                    "positionSide": "SHORT",
                    "entryPrice": "102",
                    "positionAmt": "-0.3",
                }
            ]
        )
        self.data.fetch_bars.return_value = bars(94)
        await self.process()
        self.start()
        active = self.state.snapshot().positions.get(BN)
        self.assertIsNotNone(active)
        self.assertEqual(
            (active.position_id, active.tp_count, active.stop_loss), (previous, 1, 98.5)
        )
        self.gateway.submit.assert_not_awaited()

    async def test_later_exit_preparation_consumes_verified_residual_before_rejection(
        self,
    ):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(84)
        self.gateway.position_amount.return_value = (3, 100)
        self.gateway.submit.return_value = {"status": "REJECTED"}
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            t.ScanOutcome.PROCESSED,
        )
        self.gateway.submit.assert_awaited_once()
        self.start()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()),
                self.state.snapshot(),
                NOW + dt.timedelta(minutes=2),
            )
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)

    async def test_pending_cost_survives_nonprofit_partial_exit_until_repair(self):
        self.pending_fill(t.ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.oi_5m.return_value = [{"sumOpenInterest": "80"}]
        self.gateway.position_amount.side_effect = [(6, 0), (5, 0)]
        self.gateway.submit.return_value = {"status": "EXPIRED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        snapshot = t.AccountPositions(
            (
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "positionAmt": "5",
                    "entryPrice": "103",
                },
            )
        )
        self.state.apply(
            self.engine.strategy._positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.dca_count, active.tp_count, active.take_profit),
            (103, 1, 0, 108),
        )
        self.data.oi_5m.return_value = [{"sumOpenInterest": 200}]
        decision = await self.engine.strategy.manage_position(
            BN, bars(106), self.state.snapshot(), t.MarketContext(NOW)
        )
        self.assertEqual(decision.intent.take_profit_stage, "first")
        self.gateway.submit.assert_awaited_once()

    async def test_short_unknown_cost_uses_first_target_on_full_threshold(self):
        pos = held(
            position_side=t.PositionSide.SHORT,
            strategy=(t.StrategyTag.BD,),
            take_profit=75,
            stop_loss=125,
            stop_atr_sign=1,
            guard=None,
        )
        self.seed(pos)
        self.state.remember_order(
            t.PreparedOrder(
                t.TradeIntent(t.ActionKind.ADD, BN, pos, 111, 6),
                1,
                111,
                100,
                account_equity=1000,
                notional=111,
                client_order_id="at-short",
            ),
            durable=True,
        )
        self.state.save()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(75)
        self.gateway.position_amount.side_effect = [(10, 105), (3, 105)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.tp_count, active.take_profit, active.stop_loss), (1, 71.25, 90)
        )
        await self.flush()
        self.assertEqual(self.rows("trades")[-1]["take_profit_stage"], "first")
        self.gateway.submit.assert_awaited_once()

    async def test_orphan_add_recovers_known_dca_and_target_not_just_identity(self):
        previous, data = await self.restart_with_recovered_short_order(t.ActionKind.ADD)
        await self.process()
        self.assertIn(BN, data.recovery_symbols())
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        self.state.save()
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        row = {
            "symbol": BN,
            "positionSide": "SHORT",
            "positionAmt": "-0.6",
            "entryPrice": "105",
        }
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions((row,)), self.state.snapshot(), NOW
            )
        )
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (
                active.position_id,
                active.entry_price,
                active.dca_count,
                active.take_profit,
            ),
            (previous, 105, 1, 102),
        )
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_exit_check_without_quantity_step_still_proves_residual(self):
        self.long_observation()
        self.pending_fill(t.ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.gateway.position_amount.return_value = (3, 100)
        self.data.precision.return_value = None
        self.data.fetch_bars.return_value = bars(116)
        await self.process(now=NOW + dt.timedelta(minutes=1))
        self.gateway.submit.assert_not_awaited()
        self.start()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()),
                self.state.snapshot(),
                NOW + dt.timedelta(minutes=2),
            )
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )

    async def test_conflict_after_add_rechecks_position_until_resolved(self):
        pos = held(entry_price=115)
        self.seed(pos)
        self.state.save()
        data = t.BinanceMarketData(self.gateway, Mock())
        data.cache.bootstrap_attempted = True
        data.precision = self.data.precision
        data.wait_ready = self.data.wait_ready
        data.fetch_bars = self.data.fetch_bars
        data.oi_5m = self.data.oi_5m
        data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        data.end_slot = AsyncMock()
        self.engine.strategy.data = self.engine.executor.market_data = data
        long = {
            "symbol": BN,
            "positionSide": "LONG",
            "positionAmt": "2",
            "entryPrice": 115,
        }
        short = {
            "symbol": BN,
            "positionSide": "SHORT",
            "positionAmt": "-1",
            "entryPrice": 102,
        }
        self.gateway.positions = AsyncMock(side_effect=[[long, short], [short]])
        self.gateway.position_snapshot = AsyncMock(
            side_effect=[
                t.AccountPositions((long, short)),
                t.AccountPositions((short,)),
            ]
        )
        for minute in range(4):
            await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=minute))
        self.assertEqual(self.gateway.position_snapshot.await_count, 2)
        self.assertEqual(
            self.state.snapshot().positions[BN].position_side, t.PositionSide.SHORT
        )
        self.assertNotEqual(
            self.state.snapshot().positions[BN].position_id, pos.position_id
        )
        self.assertFalse(data.recovery_symbols())
        self.gateway.submit.assert_not_awaited()

    async def test_recovered_partial_fill_positive_size_without_cost_is_not_a_deferred_close(
        self,
    ):
        previous = await self.recover_short()
        obs = self.long_observation().model_copy(
            update={"side": t.OrderSide.SELL, "strategy": (t.StrategyTag.BD,)}
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        pos = self.state.snapshot().positions[BN]
        intent = t.TradeIntent(t.ActionKind.CLOSE, BN, pos, 95, 10, 0.7, "first")
        self.state.remember_order(
            t.PreparedOrder(
                intent, 0.7, 95, 102, ratio=0.7, client_order_id="at-partial"
            ),
            durable=True,
        )
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "0.7",
        }
        self.gateway.position_amount.return_value = (0.3, 0)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        snap = self.state.snapshot()
        self.assertFalse(self.state.can_increase(BN))
        self.assertNotIn(BN, snap.pending_holdings)
        self.assertEqual(snap.positions[BN].position_id, previous)
        self.assertEqual(snap.positions[BN].stop_loss, 98.5)
        self.state.apply(
            self.engine.strategy._positions_patch(t.AccountPositions(()), snap, NOW)
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )
        self.gateway.submit.assert_not_awaited()

    async def test_orphan_long_direct_recovery_checks_oi_immediately(self):
        pos = held(strategy=(t.StrategyTag.N,), entry_price=115)
        self.seed(pos)
        self.state.remember_recovery(BN, pos)
        intent = t.TradeIntent(t.ActionKind.ADD, BN, pos, 100, 10)
        self.state.remember_order(
            t.PreparedOrder(
                intent,
                1,
                100,
                115,
                account_equity=1000,
                notional=100,
                client_order_id="at-oi",
            ),
            durable=True,
        )
        self.start()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "entryPrice": "103",
                    "positionAmt": "2",
                }
            ]
        )
        self.data.oi_5m.return_value = [{"sumOpenInterest": 80}]
        self.gateway.position_amount.side_effect = [(2, 103), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "2"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.gateway.submit.assert_awaited_once()
        self.data.oi_5m.assert_awaited_once_with(BN, require_current=True)
        self.start()
        await self.flush()
        added, exited = self.rows("trades")
        self.assertEqual(
            (exited["close_reason"], exited["position_id"], exited["dca_count"]),
            ("OI止损", added["position_id"], 1),
        )
        self.assertFalse(self.state.snapshot().positions)

    async def test_readable_order_journal_does_not_depend_on_exists_probe(self):
        self.state.save()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, BN, held(), 90, 10),
            1,
            90,
            100,
            client_order_id="at-existing",
        )
        self.state.remember_order(order, durable=True)
        journal = Path(self.state.order_journal_file)
        prior = journal.read_bytes()
        exists = t.os.path.exists

        def false_negative(path):
            return False if str(path) == str(journal) else exists(path)

        with patch.object(t.os.path, "exists", side_effect=false_negative):
            restored = t.TradingState("AUTOBN", self.path)
            restored.load()
            self.assertEqual(restored.pending_symbols(), (BN,))
            self.state.remember_recovery("OTHER", held(name="OTHER"))
        self.assertTrue(journal.read_bytes().startswith(prior))
        self.start()
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )

    async def test_unconfirmed_flat_does_not_drop_cached_live_position(self):
        pos = held()
        self.seed(pos)
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [None, (0, 0)]
        await self.process()
        self.assertIn(BN, self.state.history._last)
        await self.process(now=NOW + dt.timedelta(minutes=1))
        self.assertNotIn(BN, self.state.history._last)
        await self.flush()
        self.assertEqual(len(self.rows("market")), 2)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_missing_volume_guard_round_trips_without_inventing_a_stop(
        self,
    ):
        self.start("AUTOA")
        pos = held(name="测试", guard=None)
        entry = t.TradeIntent(t.ActionKind.OPEN, A, pos, 100, 10)
        self.assertTrue(await self.engine.execute_action(entry, t.MarketContext(NOW)))
        self.start("AUTOA")
        self.state.save()
        self.start("AUTOA")
        await self.flush()
        [trade] = self.rows("trades")
        self.assertIsNone(trade["volume_threshold"])
        active = self.state.snapshot().positions[A]
        self.assertEqual(active.position_id, pos.position_id)
        decision = await self.engine.strategy.manage_position(
            A, bars(), self.state.snapshot(), t.MarketContext(NOW)
        )
        self.assertIsNone(decision.intent)

    async def test_simulated_events_and_position_survive_restart_before_daily_save(
        self,
    ):
        self.start("AUTOA")
        obs = t.Observation(
            name="测试",
            price=100,
            timestamp=NOW.timestamp(),
            side=t.OrderSide.BUY,
            strategy=(t.StrategyTag.BZ,),
        )
        pos = held(name="测试", guard=t.VolumeStop(volume=10))
        for action, price, quantity in [
            (t.ActionKind.OPEN, 100, 100),
            (t.ActionKind.ADD, 90, 100),
            (t.ActionKind.CLOSE, 85, 200),
        ]:
            intent = t.TradeIntent(action, A, pos, price, 10, observation=obs)
            self.assertTrue(
                await self.engine.execute_action(intent, t.MarketContext(NOW))
            )
            self.start("AUTOA")
            await self.flush()
            self.assertFalse(self.state.pending_symbols())
            if action == t.ActionKind.CLOSE:
                self.assertNotIn(A, self.state.snapshot().positions)
                self.assertEqual(
                    self.state.snapshot().observations[A].reopen_pending_date,
                    "2026-12-30",
                )
            else:
                pos = self.state.snapshot().positions[A]
                self.assertEqual(pos.dca_count, int(action == t.ActionKind.ADD))
            self.assertEqual(self.rows("trades")[-1]["quantity"], quantity)
        self.state.save()
        self.start("AUTOA")
        await self.flush()
        self.assertEqual(
            [r["action"] for r in self.rows("trades")], ["OPEN", "ADD", "CLOSE"]
        )
        self.assertEqual(len({r["position_id"] for r in self.rows("trades")}), 1)
        self.assertFalse(Path(self.state.order_journal_file).exists())

    async def test_rebuild_after_confirmed_close_before_workbook_or_history_flush(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "84.5",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertFalse(self.rows("trades"))
        legacy = self.root / "close_records.xlsx"
        legacy.write_bytes(b"prior workbook stays as is")
        combined = self.root / "logs" / "close_records.xlsx"
        combined.parent.mkdir(exist_ok=True)
        combined.write_bytes(b"previous combined report")
        for _ in range(2):
            self.start()
            await self.flush()
            [row] = self.report_rows()
            [event] = self.rows("trades")
            self.assertEqual(row["订单编号"], event["execution_id"])
            self.assertEqual((row["平仓价格"], row["平仓盈亏(USDT/CNY)"]), (85, -30))
            self.assertEqual(event["fill_price"], 84.5)
        self.assertEqual(legacy.read_bytes(), b"prior workbook stays as is")
        self.assertEqual(combined.read_bytes(), b"previous combined report")
        self.gateway.submit.assert_awaited_once()

    async def test_real_quantity_precision_reports_the_increment_not_the_decimal_mask(
        self,
    ):
        self.gateway.call = AsyncMock(
            side_effect=[
                {
                    "symbols": [
                        {
                            "symbol": BN,
                            "quoteAsset": "USDT",
                            "status": "TRADING",
                            "quantityPrecision": 3,
                            "quotePrecision": 6,
                        }
                    ]
                },
                {"markPrice": "100"},
                {"leverage": 5},
            ]
        )
        self.gateway.position_snapshot = AsyncMock(return_value=t.AccountPositions(()))
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 1234.56, "equity": 1234.56, "maintenance": 1}
        )
        data = t.BinanceMarketData(self.gateway, Mock())
        await data.refresh(NOW)
        executor = t.BinanceExecutor(self.gateway, data, Mock())
        order = await executor.prepare(
            t.TradeIntent(t.ActionKind.OPEN, BN, held(), 100)
        )
        self.assertEqual(order.quantity, 1.234)
        self.assertEqual(order.quantity_step, 0.001)

    async def test_held_only_same_price_and_missing_oi(self):
        self.assertEqual(await self.process("OTHER"), t.ScanOutcome.PROCESSED)
        self.seed(held(tp_count=1))
        for minute in range(4):
            if minute == 2:
                self.data.oi_5m.side_effect = TimeoutError()
            if minute == 3:
                self.data.oi_5m.side_effect = None
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                t.ScanOutcome.PROCESSED,
            )
        await self.flush()
        rows = self.rows("market")
        self.assertEqual([r["symbol"] for r in rows], [BN] * 4)
        self.assertEqual(len({r["signal_time"] for r in rows}), 4)
        self.assertEqual([r["price"] for r in rows], [100] * 4)
        self.assertEqual(rows[0]["oi_5m"], {"value": 200, "time_ms": 1798608000000})
        self.assertEqual(rows[0]["oi_1h_peak"]["value"], 150)
        self.assertNotIn("oi_1h_peak", rows[1])
        self.assertNotIn("oi_5m", rows[1])
        self.assertEqual(rows[2]["oi_5m"], "unavailable")
        self.assertEqual(rows[3]["oi_5m"], rows[0]["oi_5m"])
        self.assertLess(rows[1]["take_profit"], rows[0]["take_profit"])
        self.assertFalse(self.rows("trades"))
        self.assertEqual(self.data.oi_5m.await_count, 4)
        self.assertEqual(self.data.oi_history.await_count, 4)

    async def test_simulated_open_add_close_and_reload(self):
        self.start("AUTOA")
        obs = t.Observation(
            name="测试",
            strategy=(t.StrategyTag.BZ,),
            price=90,
            timestamp=NOW.timestamp() - 86400,
            side=t.OrderSide.BUY,
        )
        self.state.apply(t.StatePatch(observations=((A, obs),)))
        self.data.fetch_bars.return_value = replace(
            bars(110, 1000),
            opens=(75,) * 29 + (90,),
            highs=(85,) * 29 + (120,),
            lows=(70,) * 29 + (80,),
            closes=(80,) * 29 + (110,),
            volumes=tuple(range(1, 30)) + (1000,),
        )
        self.assertEqual(await self.process(A), t.ScanOutcome.PROCESSED)
        await self.flush()
        self.assertFalse(self.rows("market"))
        self.assertEqual(self.rows("trades")[0]["action"], "OPEN")
        self.state.save()
        self.start("AUTOA")
        tomorrow = NOW + dt.timedelta(days=1)
        for i, price in enumerate([99, 89]):
            self.data.fetch_bars.return_value = replace(bars(price), volumes=(50,) * 30)
            await self.process(A, tomorrow + dt.timedelta(minutes=i))
        await self.flush()
        events = self.rows("trades")
        self.assertEqual([r["action"] for r in events], ["OPEN", "ADD", "CLOSE"])
        self.assertEqual([r["quantity"] for r in events], [100, 100, 200])
        self.assertEqual([r["fill_price"] for r in events], [110, 99, 89])
        self.assertEqual(events[1]["entry_price"], 104.5)
        self.assertEqual(events[1]["dca_count"], 1)
        self.assertEqual(events[2]["close_status"], "full")
        self.assertEqual(events[2]["atr"], 10)
        self.assertEqual(events[2]["previous_volume"], 50)
        self.assertTrue(all(r["simulated"] and r["mark_price"] is None for r in events))
        self.assertEqual(len({r["execution_id"] for r in events}), 3)
        self.assertEqual(
            len({r["position_id"] for r in events + self.rows("market")}), 1
        )
        [report] = self.report_rows()
        self.assertEqual(report["订单编号"], events[-1]["execution_id"])
        self.assertEqual(report["交易品种"], f"测试 {A}")
        self.assertEqual(report["平仓盈亏(USDT/CNY)"], -3100)
        first, last = self.rows("market")
        self.assertEqual(first["intent"], "ADD")
        self.assertEqual(last["intent"], "CLOSE")
        self.assertEqual(first["volume_threshold"], 18)
        self.assertEqual(first["previous_volume"], 50)
        self.assertEqual((first["high"] + first["low"]) / 2, 100)
        self.assertEqual(
            (first["entry_price"], first["take_profit"], first["stop_loss"]),
            (110, 130, 90),
        )
        self.assertEqual(last["entry_price"], 104.5)

    async def test_real_pending_signal_survives_restart_and_replay(self):
        self.data.fetch_bars.return_value = bars(101, 1000)
        self.data.oi_history.return_value = [
            {
                "timestamp": 1798500000000 + i * 3600000,
                "sumOpenInterest": 99 + 2 * (i % 2),
            }
            for i in range(30)
        ]
        self.data.lsr_1h = AsyncMock(
            return_value=[
                {"timestamp": 1798500000000 + 23 * 3600000, "longAccount": 0.5}
            ]
        )
        self.data.lsr_5m = AsyncMock(
            return_value=[{"longShortRatio": 0.5, "longAccount": 0.3}]
        )
        self.data.basis_rate = AsyncMock(return_value=0)
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "101.5"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {"status": "NEW"}
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        order = self.state.pending_order(BN)
        await self.flush()
        self.assertFalse(self.rows("trades") or self.rows("market"))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1.25",
            "avgPrice": "101.8",
            "orderId": 123,
            "updateTime": 1798608000200,
        }
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(days=2)), t.ScanOutcome.PROCESSED
        )
        self.data.fetch_bars.assert_not_awaited()
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(self.gateway.query_order.await_count, 2)
        self.assertFalse(self.rows("market"))
        self.assertFalse(self.rows("trades"))
        self.start()
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)
        self.start()
        await self.flush()
        self.state.save()
        self.assertFalse(Path(self.state.order_journal_file).exists())
        self.assertNotIn("UNWRITTEN_TRADES", json.loads(self.path.read_bytes()))
        [event] = self.rows("trades")
        self.assertEqual(
            event["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertEqual(event["execution_id"], order.client_order_id)
        self.assertEqual(dt.datetime.fromisoformat(event["signal_time"]), NOW)
        self.assertEqual(
            (event["signal_price"], event["mark_price"], event["fill_price"]),
            (101, 101.5, 101.8),
        )
        self.assertEqual((event["quantity"], event["exchange_order_id"]), (1.25, 123))
        self.assertEqual(
            (event["hl2"], event["atr"], event["stop_atr_sign"]), (100, 10, -1)
        )
        self.assertEqual(event["oi_5m"]["value"], 200)
        self.assertGreater(event["oi_threshold"], 100)
        self.assertTrue(event["strategy_version"])
        self.assertNotIn("account_equity", event)

    async def test_profit_cancel_during_check_and_absent_price(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(110)
        self.gateway.position_amount.side_effect = [(10, 100), asyncio.CancelledError()]
        self.gateway.submit.return_value = {
            "status": "CANCELED",
            "executedQty": "3",
            "price": "500",
        }
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual((event["quantity"], event["tp_count"]), (3, 1))
        self.assertIsNone(event["fill_price"])
        self.assertIsNone(event["mark_price"])
        self.assertEqual(event["close_status"], "unknown")
        self.assertEqual(event["stop_loss"], 105)
        self.assertEqual(event["before"]["stop_loss"], 90)
        self.assertEqual(self.report_rows()[0]["平仓价格"], 110)
        self.gateway.submit.assert_awaited_once()

    async def test_trade_log_unwritable_does_not_change_orders_and_retries(self):
        self.seed(held())
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "cumQuote": "84.5",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        directory = self.root / "logs" / "autobn"
        directory.mkdir(parents=True, exist_ok=True)
        blocker = directory / "trades"
        blocker.write_text("preserve")
        with self.assertLogs(level="ERROR"):
            await self.flush()
        self.assertEqual(blocker.read_text(), "preserve")
        self.assertIsNone(self.state.pending_order(BN))
        self.assertFalse(self.state.snapshot().positions)
        self.state.save()
        blocker.unlink()
        self.start()
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual(event["fill_price"], 84.5)
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_short_confirmation_keeps_source_time_and_does_not_refetch(self):
        data = t.BinanceMarketData(self.gateway, Mock())
        data.oi_history = AsyncMock(return_value=[{"sumOpenInterest": 100}] * 30)
        data.oi_5m = AsyncMock(
            return_value=[{"timestamp": 1798608000, "sumOpenInterest": 80}]
        )
        confirmation = await t.AUTOBN(data).check_side(BN, "SHORT", NOW)
        self.assertEqual(confirmation.oi, t.OIReading(80, 1798608000000))
        data.oi_history.assert_awaited_once_with(BN, NOW, "1d")
        data.oi_5m.assert_awaited_once_with(BN)

    async def test_reversal_records_two_fills_but_just_one_held_check(self):
        original = held()
        obs = t.Observation(
            name=BN,
            strategy=(t.StrategyTag.BD,),
            price=102,
            timestamp=NOW.timestamp() - 100,
            side=t.OrderSide.SELL,
        )
        self.state.apply(
            t.StatePatch(positions=((BN, original),), observations=((BN, obs),))
        )
        self.data.fetch_bars.return_value = replace(bars(99), quote_ms=1798611234123)
        self.data.bd_oi_windows = AsyncMock(
            return_value=(t.OIReading(80, 1798608000000), (100,))
        )
        self.data.basis_rate = AsyncMock(return_value=0.0)
        self.gateway.position_amount.side_effect = [(3, 100), (0, 0)]
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "98.75"}, {"leverage": 5}]
        )
        self.gateway.submit.side_effect = [
            {
                "status": "FILLED",
                "executedQty": "3",
                "avgPrice": "99.1",
                "orderId": 123,
            },
            {
                "status": "FILLED",
                "executedQty": "10",
                "avgPrice": "98.9",
                "orderId": 124,
            },
        ]
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        closing, opening = self.rows("trades")
        [row] = self.rows("market")
        self.assertEqual(row["position_id"], original.position_id)
        self.assertEqual(closing["position_id"], original.position_id)
        self.assertNotEqual(opening["position_id"], original.position_id)
        self.assertEqual(
            opening["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertEqual((closing["action"], opening["action"]), ("CLOSE", "OPEN"))
        self.assertEqual(
            (closing["close_status"], opening["mark_price"]), ("full", 98.75)
        )
        self.assertEqual(opening["oi_5m"]["value"], 80)
        self.assertEqual(row["quote_ms"], 1798611234123)
        self.assertEqual(self.gateway.submit.await_count, 2)
        self.data.oi_5m.assert_not_awaited()

    async def test_held_scan_vs_same_day_insufficient_history_and_pending(self):
        self.start("AUTOA")
        self.seed(held(name="测试", date=20261230, guard=t.VolumeStop(volume=1)), A)
        await self.process(A)
        tomorrow = NOW + dt.timedelta(days=1)
        self.data.fetch_bars.return_value = t.MarketBars.from_binance(
            [(0, 100, 105, 95, 100, 5)]
        )
        await self.process(A, tomorrow)
        self.data.fetch_bars.return_value = bars()
        await self.process(A, tomorrow + dt.timedelta(minutes=1), exit_only=True)
        await self.flush()
        [row] = self.rows("market")
        self.assertTrue(row["exit_only"])
        self.assertFalse(self.rows("trades"))

    async def test_close_status_uses_actual_remaining_not_planned_ratio(self):
        self.data.fetch_bars.return_value = bars(110)
        self.gateway.position_amount.side_effect = [
            (10, 100),
            (0, 0),
            (0.1, 100),
            (0.04, 100),
        ]
        self.gateway.submit.side_effect = [
            {"status": "FILLED", "executedQty": "7", "avgPrice": "109.75"},
            {"status": "EXPIRED", "executedQty": "0.06", "avgPrice": "110.25"},
        ]
        for minute in range(2):
            self.seed(held())
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                t.ScanOutcome.PROCESSED,
            )
        await self.flush()
        events = self.rows("trades")
        self.assertEqual([e["close_status"] for e in events], ["full", "partial"])
        self.assertEqual([e["quantity"] for e in events], [7, 0.06])
        self.assertEqual([e["quantity_step"] for e in events], [0.001, 0.001])
        self.assertEqual(self.data.precision.call_count, 2)
        self.assertEqual([e["tp_count"] for e in events], [1, 1])
        self.assertEqual([e["fill_price"] for e in events], [109.75, 110.25])
        self.assertEqual(
            [r["平仓比例"] for r in self.report_rows()],
            ["70.00%", "100.00%"],
        )
        self.assertEqual(self.gateway.position_amount.await_count, 4)
        self.data.oi_5m.assert_not_awaited()

    async def test_live_add_records_post_check_average_not_fill_or_signal(self):
        self.seed(held(entry_price=115))
        self.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": "115"}]
        )
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "100.2"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "99.8",
        }
        self.gateway.position_amount.return_value = (4, 107.4)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["action"], "ADD")
        self.assertEqual(
            (
                trade["signal_price"],
                trade["mark_price"],
                trade["fill_price"],
                trade["entry_price"],
            ),
            (100, 100.2, 99.8, 107.4),
        )
        self.assertEqual(trade["take_profit"], 112.4)
        self.assertEqual(trade["dca_count"], 1)
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 107.4)
        self.gateway.position_amount.assert_awaited_once()
        self.assertFalse(self.report_rows())

    async def test_recovered_account_is_not_a_fake_open(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "SHORT", "entryPrice": "105"}]
        )
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIn(BN, self.state.snapshot().positions)
        await self.flush()
        self.assertFalse(self.rows("trades") or self.rows("market"))
        self.gateway.submit.assert_not_awaited()

    async def test_order_fill_does_not_fabricate_quantity_or_average(self):
        self.seed(held())
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "origQty": "1",
            "price": "85",
            "cumQuote": "85",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertIsNone(trade["quantity"])
        self.assertIsNone(trade["fill_price"])
        self.assertEqual(trade["strategy_quantity"], 1)
        self.assertEqual(self.report_rows()[0]["平仓数量"], 1)

    async def test_non_fills_do_not_create_trades_or_pending_market_samples(self):
        original = held()
        self.seed(original)
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.CLOSE, BN, original, 90),
            1,
            90,
            100,
            client_order_id="at-test",
        )
        for status in (
            t.ExecutionStatus.UNKNOWN,
            t.ExecutionStatus.FAILED,
            t.ExecutionStatus.ABSENT,
            t.ExecutionStatus.NO_POSITION,
        ):
            self.state.remember_order(order, durable=True)
            self.engine.executor.reconcile = AsyncMock(
                return_value=t.ExecutionResult(status)
            )
            await self.process()
            self.assertEqual(
                self.state.pending_order(BN) is not None,
                status == t.ExecutionStatus.UNKNOWN,
            )
        await self.flush()
        self.data.fetch_bars.assert_not_awaited()
        self.assertFalse(self.rows("market") or self.rows("trades"))
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.report_rows())

    async def test_cycle_flushes_when_no_intent_and_price_stop_does_not_request_oi(
        self,
    ):
        self.seed(held(tp_count=1))
        self.data.bootstrap = AsyncMock()
        self.data.universe.return_value = ()
        self.data.positions_snapshot.return_value = None
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        await self.engine.run_market_cycle(NOW)
        self.assertEqual(len(self.rows("market")), 1)
        self.data.oi_5m.reset_mock()
        self.data.oi_history.reset_mock()
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "not-a-number",
        }
        self.data.fetch_bars.return_value = bars(89)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual(len(self.rows("market")), 2)
        [closing] = self.rows("trades")
        self.assertIsNone(closing["fill_price"])
        self.assertEqual(closing["close_status"], "full")
        self.data.oi_5m.assert_not_awaited()
        self.data.oi_history.assert_not_awaited()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_missing_threshold_distinguishes_recovery_from_missing_reading(self):
        self.seed(held(guard=None))
        self.data.oi_history.side_effect = TimeoutError()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.data.oi_history.side_effect = None
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            t.ScanOutcome.PROCESSED,
        )
        await self.flush()
        first, second = self.rows("market")
        self.assertEqual(first["oi_5m"], {"value": 200, "time_ms": 1798608000000})
        self.assertEqual(first["recovered_oi_threshold"], "unavailable")
        self.assertEqual(second["recovered_oi_threshold"], 150)
        self.assertEqual(self.state.snapshot().positions[BN].guard.open_interest, 150)
        self.assertEqual(self.data.oi_5m.await_count, 2)
        self.assertEqual(self.data.oi_history.await_count, 2)

    async def test_bad_optional_exchange_field_does_not_drop_the_fill(self):
        self.seed(held())
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
            "orderId": object(),
            "updateTime": False,
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual(event["fill_price"], 84.5)
        self.assertIsNone(event["exchange_order_id"])
        self.assertIsNone(event["exchange_update_ms"])
        self.gateway.submit.assert_awaited_once()

    async def test_invalid_pending_signal_metadata_never_fabricates_or_masks_a_fill(
        self,
    ):
        original = held()
        self.seed(original)
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.CLOSE, BN, original, 89),
            3,
            89,
            100,
            client_order_id="at-abc",
        )
        self.state.remember_order(order)
        state = self.state.serialize()
        state["PENDING_ORDERS"][BN]["signal"] = "bad"
        self.path.write_text(json.dumps(state))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "3",
            "avgPrice": "88.8",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [fill] = self.rows("trades")
        self.assertIsNone(fill["signal_time"])
        self.assertIsNone(fill["strategy_version"])
        self.assertEqual(fill["execution_id"], "at-abc")
        self.assertEqual(fill["fill_price"], 88.8)
        self.data.fetch_bars.assert_not_awaited()
        self.gateway.submit.assert_not_awaited()

    async def test_retry_after_resolved_failure_does_not_submit_again(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        self.gateway.query_order.return_value = self.gateway.submit.return_value
        original = self.state._append_order_event

        def append(event):
            if event["type"] == "resolved":
                raise OSError("offline")
            original(event)

        with patch.object(self.state, "_append_order_event", side_effect=append):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        self.assertIsNotNone(self.state.pending_order(BN))
        self.start()
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            t.ScanOutcome.PROCESSED,
        )
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual(event["fill_price"], 84.5)
        self.gateway.submit.assert_awaited_once()
        self.gateway.query_order.assert_awaited_once()
        self.assertIsNone(self.state.pending_order(BN))

    async def test_known_fill_survives_failed_resolution_and_later_absence(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        original = self.state._append_order_event

        def fail_resolution(event):
            if event["type"] == "resolved":
                raise OSError("disk")
            original(event)

        with patch.object(
            self.state, "_append_order_event", side_effect=fail_resolution
        ):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        pending = self.state.pending_order(BN)
        self.assertIsNotNone(pending)
        self.state.save()
        self.start()
        self.gateway.query_order.side_effect = t.BadRequestError("missing", -2013)
        self.gateway.confirm_no_exposure = AsyncMock(return_value=True)
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], pending.client_order_id)
        self.assertEqual((trade["fill_price"], trade["close_status"]), (84.5, "full"))
        self.gateway.confirm_no_exposure.assert_awaited_once_with(BN)
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_unserializable_quote_time_cannot_prevent_submission(self):
        self.seed(held())
        self.data.fetch_bars.return_value = replace(bars(85), quote_ms=object())
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.gateway.submit.assert_awaited_once()
        await self.flush()
        self.assertIsNone(self.rows("trades")[0]["quote_ms"])
        self.assertIsNone(self.rows("market")[0]["quote_ms"])

    async def test_conflict_is_visible_even_when_exit_precedes_add_check(self):
        self.seed(
            held(
                position_side=t.PositionSide.SHORT,
                strategy=(t.StrategyTag.BD,),
                take_profit=70,
                stop_loss=115,
                stop_atr_sign=1,
                guard=None,
            )
        )
        self.data.recovery_symbols.return_value = (BN,)
        self.data.fetch_bars.return_value = bars(94)
        self.gateway.position_amount.side_effect = [(10, 100), (3, 100)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [check] = self.rows("market")
        [trade] = self.rows("trades")
        self.assertEqual(trade["take_profit_stage"], "first")
        self.assertTrue(check["exit_only"])
        self.assertTrue(trade["exit_only"])

    async def test_failed_reverse_long_keeps_partial_inputs_without_extra_queries(self):
        self.seed(
            held(
                position_side=t.PositionSide.SHORT,
                strategy=(t.StrategyTag.BD,),
                take_profit=75,
                stop_loss=115,
                stop_atr_sign=1,
                guard=None,
            )
        )
        self.long_observation()
        self.data.fetch_bars.return_value = bars(101, 15)
        stamp = 1798608000000
        self.data.oi_5m.return_value = [{"sumOpenInterest": "100", "timestamp": stamp}]
        self.data.oi_history.side_effect = [
            [{"sumOpenInterest": "150", "timestamp": stamp}] * 30,
            TimeoutError(),
        ]
        for minute in range(2):
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                t.ScanOutcome.PROCESSED,
            )
        self.data.fetch_bars.return_value = bars(100, 15)
        await self.process(now=NOW + dt.timedelta(minutes=2))
        await self.flush()
        first, second, third = self.rows("market")
        self.assertIs(first["reversal"], False)
        self.assertEqual(first["reversal_oi_5m"], {"value": 100, "time_ms": stamp})
        self.assertEqual(first["reversal_oi_1h_peak"], {"value": 150, "time_ms": stamp})
        self.assertEqual(second["reversal"], "unavailable")
        self.assertEqual(second["reversal_oi_1h_peak"], "unavailable")
        self.assertEqual((first | second)["reversal_oi_5m"]["value"], 100)
        self.assertIsNone(third["reversal_oi_5m"])
        self.assertIsNone(third["reversal_oi_1h_peak"])
        self.assertEqual(self.data.oi_5m.await_count, 2)
        self.assertEqual(self.data.oi_history.await_count, 2)
        self.gateway.submit.assert_not_awaited()

    async def test_reverse_short_does_not_overwrite_strict_management_oi(self):
        self.seed(held())
        obs = self.long_observation().model_copy(
            update={"side": t.OrderSide.SELL, "strategy": (t.StrategyTag.BD,)}
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        self.data.fetch_bars.return_value = bars(99)
        self.data.bd_oi_windows = AsyncMock(return_value=(t.OIReading(95), (100,)))
        self.data.oi_5m.return_value = [{"sumOpenInterest": 80}]
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "2"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [check] = self.rows("market")
        [fill] = self.rows("trades")
        for row in (check, fill):
            self.assertIs(row["reversal"], False)
            self.assertEqual(row["reversal_oi_5m"]["value"], 95)
            self.assertEqual(row["oi_5m"]["value"], 80)
        self.assertEqual(fill["close_reason"], "OI止损")
        self.data.oi_5m.assert_awaited_once_with(BN, require_current=True)
        self.data.bd_oi_windows.assert_awaited_once_with(BN, NOW)
        self.gateway.submit.assert_awaited_once()

    async def test_reversal_confirmation_error_is_not_a_negative_signal(self):
        self.seed(held())
        obs = t.Observation(
            name=BN,
            strategy=(t.StrategyTag.BD,),
            price=102,
            timestamp=NOW.timestamp() - 10,
            side=t.OrderSide.SELL,
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        self.data.fetch_bars.return_value = bars(99)
        self.data.bd_oi_windows = AsyncMock(
            side_effect=[TimeoutError(), (None, None), (t.OIReading(95), (100,))]
        )
        for minute in range(3):
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                t.ScanOutcome.PROCESSED,
            )
        await self.flush()
        first, second, third = self.rows("market")
        self.assertEqual(first["reversal"], "unavailable")
        self.assertNotIn("reversal", second)
        self.assertIs(third["reversal"], False)
        self.assertEqual(self.data.bd_oi_windows.await_count, 3)
        self.assertEqual(self.data.oi_5m.await_count, 3)
        self.gateway.submit.assert_not_awaited()

    async def test_recovery_stop_check_survives_rejected_order(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": "105"}]
        )
        self.data.oi_history.return_value = [{"sumOpenInterest": 210}] * 30
        self.gateway.position_amount.return_value = (1, 105)
        self.gateway.submit.return_value = {"status": "REJECTED"}
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("market")
        self.assertEqual(
            (row["intent"], row["oi_5m"]["value"], row["recovered_oi_threshold"]),
            ("CLOSE", 200, 210),
        )
        self.assertEqual(
            row["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertFalse(self.rows("trades"))
        self.data.oi_5m.assert_awaited_once_with(BN, require_current=False)
        self.data.oi_history.assert_awaited_once_with(BN, NOW, "1h")

    async def recover_short(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "SHORT", "entryPrice": "102"}]
        )
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.data.gateway.positions.assert_awaited_once_with(BN)
        self.data.recovery_symbols.return_value = ()
        return self.state.snapshot().positions[BN].position_id

    async def test_recovered_identity_survives_crash_without_restoring_stale_exposure(
        self,
    ):
        original_id = await self.recover_short()
        await self.process(now=NOW + dt.timedelta(minutes=1))
        await self.flush()
        self.start()
        self.assertFalse(self.state.snapshot().positions)
        self.state.save()
        self.start()
        self.assertFalse(self.state.snapshot().positions)
        self.assertEqual(await self.recover_short(), original_id)
        snapshot = self.state.snapshot()
        patch = self.engine.strategy._positions_patch(
            t.AccountPositions(
                ({"symbol": BN, "positionSide": "SHORT", "entryPrice": "102"},)
            ),
            snapshot,
            NOW,
        )
        self.state.apply(patch)
        self.assertEqual(
            self.state.snapshot().recovery_ids[(BN, t.PositionSide.SHORT)], original_id
        )
        self.data.fetch_bars.return_value = bars(112)
        self.gateway.position_amount.side_effect = [(1, 102), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "1"}
        await self.process(now=NOW + dt.timedelta(minutes=2))
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["position_id"], original_id)
        self.assertEqual(
            [r["position_id"] for r in self.rows("market")], [original_id] * 2
        )
        self.start()
        next_id = await self.recover_short()
        self.assertNotEqual(next_id, original_id)
        self.start()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = t.AccountPositions(())
        _, patch = await self.engine.strategy.prepare_cycle(NOW, self.state.snapshot())
        self.state.apply(patch)
        self.start()
        self.assertNotEqual(await self.recover_short(), next_id)

    async def test_confirmed_empty_account_ends_recovered_identity_without_an_order(
        self,
    ):
        previous = await self.recover_short()
        self.data.fetch_bars.return_value = bars(112)
        self.gateway.position_amount.return_value = (0, 0)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        await self.flush()
        self.start()
        self.assertNotEqual(await self.recover_short(), previous)
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.rows("trades"))

    async def test_account_flat_supersedes_saved_position_without_resolving_pending(
        self,
    ):
        previous = await self.recover_short()
        original = self.state.snapshot().positions[BN]
        self.state.save()
        self.start()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = None
        _, patch = await self.engine.strategy.prepare_cycle(NOW, self.state.snapshot())
        self.state.apply(patch)
        self.assertEqual(self.state.snapshot().positions[BN].position_id, previous)
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.CLOSE, BN, original, 112),
            1,
            112,
            102,
            client_order_id="at-still-pending",
        )
        self.state.remember_order(order, durable=True)
        self.data.positions_snapshot.return_value = t.AccountPositions(())
        _, patch = await self.engine.strategy.prepare_cycle(NOW, self.state.snapshot())
        self.state.apply(patch)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.query_order.return_value = {
            "status": "EXPIRED",
            "executedQty": "0",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertNotEqual(await self.recover_short(), previous)
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.rows("trades"))

    async def test_missing_ordinary_position_cannot_reappear_from_saved_snapshot(self):
        original = held()
        self.seed(original)
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.return_value = (0, 0)
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.fetch_bars.return_value = bars()
        self.data.recovery_symbols.return_value = (BN,)
        self.data.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": 100}]
        )
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertNotEqual(
            self.state.snapshot().positions[BN].position_id, original.position_id
        )
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.rows("trades"))

    async def test_account_flat_without_pending_keeps_observation_and_other_position(
        self,
    ):
        previous = await self.recover_short()
        other = held(name="OTHER")
        self.seed(other, "OTHER")
        obs = t.Observation(
            name=BN,
            strategy=(t.StrategyTag.BD,),
            price=100,
            timestamp=NOW.timestamp(),
            side=t.OrderSide.SELL,
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        self.state.save()
        self.start()
        self.data.refresh = AsyncMock(return_value=True)
        self.data.positions_snapshot.return_value = t.AccountPositions(
            ({"symbol": "OTHER", "positionSide": "LONG", "entryPrice": "100"},)
        )
        _, updates = await self.engine.strategy.refresh_universe(
            NOW, self.state.snapshot()
        )
        self.state.apply(updates)
        self.start()
        self.assertEqual(self.state.snapshot().positions, {"OTHER": other})
        self.assertEqual(self.state.snapshot().observations, {BN: obs})
        self.assertNotEqual(await self.recover_short(), previous)
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.rows("trades"))

    async def test_flat_during_add_preparation_preserves_cooldown_without_faking_a_fill(
        self,
    ):
        self.seed(held(entry_price=115))
        obs = t.Observation(
            name=BN,
            strategy=(t.StrategyTag.BZ,),
            price=115,
            timestamp=NOW.timestamp(),
            side=t.OrderSide.BUY,
        )
        self.state.apply(t.StatePatch(observations=((BN, obs),)))
        self.state.save()
        self.gateway.positions = AsyncMock(return_value=[])
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.gateway.positions.assert_awaited_once_with()
        self.start()
        snap = self.state.snapshot()
        self.assertNotIn(BN, snap.positions)
        self.assertTrue(
            snap.observations[BN].is_reopen_cooldown_active(NOW.timestamp())
        )
        self.assertFalse(self.state.pending_symbols())
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.report_rows())
        self.assertFalse(self.rows("trades"))

    async def test_account_flat_then_pending_close_is_confirmed_once(self):
        original = held()
        self.seed(original)
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.CLOSE, BN, original, 85),
            2,
            85,
            100,
            client_order_id="at-await-close",
        )
        self.state.remember_order(order, durable=True)
        self.state.save()
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.query_order.side_effect = [
            {"status": "NEW"},
            {"status": "FILLED", "executedQty": "2", "avgPrice": "84.5"},
        ]
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.start()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["position_id"], original.position_id)
        self.assertEqual(trade["execution_id"], order.client_order_id)
        self.assertEqual(trade["close_status"], "full")
        self.assertEqual(
            [c.args for c in self.gateway.query_order.await_args_list],
            [(BN, order.client_order_id)] * 2,
        )
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )
        self.assertFalse(self.rows("market"))
        self.gateway.submit.assert_not_awaited()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_flat_event_replays_sibling_position_updates_after_crash(self):
        original = held()
        sibling = held(name="OTHER", entry_price=100)
        self.seed(original, BN)
        self.seed(sibling, "OTHER")
        self.state.save()
        rows = [{"symbol": "OTHER", "positionSide": "LONG", "entryPrice": "101"}]
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(tuple(rows)), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(self.state.snapshot().positions["OTHER"].entry_price, 101)

    async def test_flat_event_write_failure_preserves_pending_without_stale_position(
        self,
    ):
        original = held()
        self.seed(original)
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.CLOSE, BN, original, 85),
            1,
            85,
            100,
            client_order_id="at-flat-write-failure",
        )
        self.state.remember_order(order, durable=True)
        self.state.save()
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertLogs(level="ERROR"),
        ):
            self.state.apply(
                self.engine.strategy._positions_patch(
                    t.AccountPositions(()), self.state.snapshot(), NOW
                )
            )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.gateway.submit.assert_not_awaited()

    async def test_failed_flat_snapshot_blocks_increase_only_and_retries_next_cycle(
        self,
    ):
        self.seed(held())
        self.state.save()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [t.AccountPositions(()), None]
        self.data.universe.return_value = ()
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            patch.object(self.state, "save", side_effect=OSError("disk")),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        self.assertNotIn(BN, self.state.snapshot().positions)
        with patch.object(
            self.engine.executor, "prepare", return_value=None
        ) as prepare:
            for kind in (t.ActionKind.OPEN, t.ActionKind.ADD):
                self.assertFalse(
                    await self.engine.execute_action(
                        t.TradeIntent(kind, BN, held(), 100), t.MarketContext(NOW)
                    )
                )
            prepare.assert_not_awaited()
            for symbol, kind in (("OTHER", t.ActionKind.ADD), (BN, t.ActionKind.CLOSE)):
                await self.engine.execute_action(
                    t.TradeIntent(kind, symbol, held(), 100), t.MarketContext(NOW)
                )
            self.assertEqual(prepare.await_count, 2)
            await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
            await self.engine.execute_action(
                t.TradeIntent(t.ActionKind.OPEN, BN, held(), 100), t.MarketContext(NOW)
            )
            self.assertEqual(prepare.await_count, 3)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.fetch_bars.assert_not_awaited()
        self.gateway.submit.assert_not_awaited()

    async def test_position_side_change_does_not_restore_the_other_side_from_snapshot(
        self,
    ):
        original = held()
        self.seed(original)
        self.state.save()
        rows = [{"symbol": BN, "positionSide": "SHORT", "entryPrice": "102"}]
        self.state.apply(
            self.engine.strategy._positions_patch(
                t.AccountPositions(tuple(rows)), self.state.snapshot(), NOW
            )
        )
        self.data.require_position_recovery.assert_called_once_with(BN, "SHORT")
        current = await self.recover_short()
        self.assertNotEqual(current, original.position_id)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(await self.recover_short(), current)
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.rows("trades"))

    async def test_expired_unfilled_close_preserves_recovery_across_restarts(self):
        original = await self.recover_short()
        self.data.fetch_bars.return_value = bars(112)
        self.gateway.position_amount.return_value = (1, 102)
        self.gateway.submit.return_value = {"status": "NEW"}
        self.gateway.query_order.side_effect = [
            {"status": "NEW"},
            {"status": "EXPIRED", "executedQty": "0"},
        ]
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        await self.flush()
        self.start()
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        self.assertEqual(await self.recover_short(), original)
        await self.process(now=NOW + dt.timedelta(minutes=2))
        await self.flush()
        self.assertEqual(
            [r["position_id"] for r in self.rows("market")], [original, original]
        )
        self.gateway.submit.assert_awaited_once()
        self.assertFalse(self.rows("trades"))

    async def test_invalid_unicode_in_version_keeps_confirmed_fill_and_signal_time(
        self,
    ):
        pos = held()
        self.seed(pos)
        self.state.remember_order(
            t.PreparedOrder(
                t.TradeIntent(t.ActionKind.CLOSE, BN, pos, 89),
                3,
                89,
                100,
                client_order_id="at-t",
            )
        )
        raw = self.state.serialize()
        raw["PENDING_ORDERS"][BN]["signal"] = {
            "signal_time": NOW.isoformat(),
            "strategy_version": "\ud800",
        }
        self.path.write_text(json.dumps(raw))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "3",
            "avgPrice": "88.8",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertIsNone(row["strategy_version"])
        self.assertEqual(row["signal_time"], NOW.isoformat())
        self.assertEqual((row["execution_id"], row["fill_price"]), ("at-t", 88.8))
        self.assertIsNone(self.state.pending_order(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_confirmation_is_archived_even_if_resolution_stays_pending(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        original = self.state._append_order_event

        def fail_resolution(event):
            if event["type"] == "resolved":
                raise OSError("disk")
            original(event)

        with (
            patch.object(
                self.state, "_append_order_event", side_effect=fail_resolution
            ),
            patch.object(t, "market_time", side_effect=lambda now=None: now or NOW),
        ):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        self.start()
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        await self.flush()
        [first] = self.rows("trades")
        self.assertEqual(first["confirmed_time"], NOW.isoformat())
        self.state.save()
        self.start()
        later = NOW + dt.timedelta(days=5)
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.6",
        }
        with patch.object(t, "market_time", side_effect=lambda now=None: now or later):
            self.assertEqual(await self.process(now=later), t.ScanOutcome.PROCESSED)
        await self.flush()
        self.start()
        await self.flush()
        self.assertEqual(self.rows("trades"), [first])
        self.assertEqual(first["fill_price"], 84.5)
        self.assertIsNone(self.state.pending_order(BN))
        self.gateway.submit.assert_awaited_once()

    async def test_broken_metadata_in_pending_never_leaks_into_archive(self):
        self.seed(held())
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.CLOSE, BN, held(), 89),
            3,
            89,
            100,
            client_order_id="at-t",
        )
        self.state.remember_order(order)
        raw = self.state.serialize()
        raw["PENDING_ORDERS"][BN]["signal"] = {
            "arbitrary": "not part of signal",
            "signal_time": "invalid",
            "strategy_version": {},
            "quote_ms": False,
            "position_id": "other",
        }
        self.path.write_text(json.dumps(raw))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "3",
            "avgPrice": "88.8",
        }
        self.assertEqual(await self.process(), t.ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("trades")
        self.assertNotIn("arbitrary", row)
        self.assertIsNone(row["signal_time"])
        self.assertIsNone(row["strategy_version"])
        self.assertIsNone(row["quote_ms"])
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertEqual(row["quantity"], 3)

    async def test_lost_journal_and_cross_month_recheck_do_not_duplicate_fill(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        append = self.state._append_order_event

        def fail_after_submit(event):
            if self.gateway.submit.await_count:
                raise OSError("order recovery file temporarily unavailable")
            append(event)

        with (
            patch.object(t, "market_time", side_effect=lambda x=None: x or NOW),
            patch.object(
                self.state, "_append_order_event", side_effect=fail_after_submit
            ),
            self.assertLogs(level="ERROR"),
        ):
            self.assertEqual(await self.process(), t.ScanOutcome.FAILED)
        self.assertIsNotNone(self.state.pending_order(BN))
        await self.flush()
        [original] = self.rows("trades")
        self.start()
        self.gateway.query_order.return_value = self.gateway.submit.return_value
        later = NOW + dt.timedelta(days=40)
        with patch.object(t, "market_time", side_effect=lambda x=None: x or later):
            self.assertEqual(await self.process(now=later), t.ScanOutcome.PROCESSED)
        await self.flush()
        self.start()
        await self.flush()
        self.gateway.submit.assert_awaited_once()
        self.gateway.query_order.assert_awaited_once()
        self.assertIsNone(self.state.pending_order(BN))
        self.assertEqual(self.rows("trades"), [original])
        [row] = self.report_rows()
        self.assertEqual(row["订单编号"], original["execution_id"])
        self.assertTrue((self.root / "logs/close_records_2026.xlsx").is_file())
        self.assertFalse((self.root / "logs/close_records_2027.xlsx").exists())

    async def test_first_confirmation_after_month_end_uses_confirmation_month(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "NEW"}
        self.gateway.query_order.side_effect = [
            {"status": "NEW"},
            {"status": "FILLED", "executedQty": "1", "avgPrice": "84.5"},
        ]
        self.assertEqual(await self.process(), t.ScanOutcome.PENDING)
        self.start()
        later = NOW + dt.timedelta(days=40)
        with patch.object(t, "market_time", side_effect=lambda x=None: x or later):
            self.assertEqual(await self.process(now=later), t.ScanOutcome.PROCESSED)
        await self.flush()
        self.start()
        await self.flush()
        [original] = self.rows("trades")
        self.assertEqual(original["confirmed_time"], later.isoformat())
        self.assertEqual(original["signal_time"], NOW.isoformat())
        self.assertTrue(
            (self.state.history.root / "trades" / "2027-02.jsonl").is_file()
        )
        [row] = self.report_rows()
        self.assertEqual(row["订单编号"], original["execution_id"])
        self.assertEqual(row["平仓时间"], later.strftime("%Y-%m-%d %H:%M:%S"))
        self.assertTrue((self.root / "logs/close_records_2027.xlsx").is_file())
        self.assertFalse((self.root / "logs/close_records_2026.xlsx").exists())
        self.gateway.submit.assert_awaited_once()


class QuoteTimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_time_is_not_the_lunch_scan_time(self):
        data = t.AshareMarketData(Mock(), Mock())
        now = NOW.replace(hour=12, minute=5)
        quote = [""] * 35
        quote[2], quote[30] = A, "20261230113000"
        quote[3], quote[5], quote[6], quote[33], quote[34] = (
            "100.2",
            "100.1",
            "1300",
            "102.5",
            "99.5",
        )
        data._quote_payload = AsyncMock(
            return_value={
                "qt": {"sh600000": quote},
                "qfqday": [["2026-12-29", 100, 99, 101, 98, 1200]],
            }
        )
        result = await data.fetch_bars(A, t.MarketContext(now))
        self.assertEqual(
            result.quote_ms, int(now.replace(hour=11, minute=30).timestamp() * 1000)
        )
        self.assertEqual((result.price, result.volumes[-2:]), (100.2, (1200, 1300)))
        data._quote_payload.assert_awaited_once_with(A)

    async def test_price_and_event_time_are_from_same_update_after_history_fetch(self):
        data = t.BinanceMarketData(Mock(), Mock())
        ms = int(NOW.timestamp() * 1000)
        day = data.KLINE_INTERVAL_MS
        start = ms // day * day
        data._active_generation = 1
        data._slot_deadline = float("inf")
        data._latest_klines[BN] = (ms - 500, (start, 100, 110, 90, 101, 1000))

        async def history(*args, **kwargs):
            data._latest_klines[BN] = (ms, (start, 100, 110, 90, 102, 2000))
            return [(start - i * day, 100, 110, 90, 100, 100) for i in range(29, 0, -1)]

        data.gateway.call = AsyncMock(side_effect=history)
        with patch("autoTrade_pm_refactored.time.time", return_value=NOW.timestamp()):
            result = await data.fetch_bars(BN, t.MarketContext(NOW))
        self.assertEqual(
            (result.quote_ms, result.price, result.volumes[-1]), (ms, 102, 2000)
        )
        data.gateway.call.assert_awaited_once()


class HistoryStorageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        self.path.write_text("{}")
        self.history = self.load().history
        self.root = self.path.parent / "logs" / "autobn"
        self.event = {"execution_id": "original", "confirmed_time": NOW.isoformat()}

    def load(self):
        state = t.TradingState("AUTOBN", self.path)
        state.load()
        return state

    def check(self, when=NOW, position_id="pos"):
        row = {
            "signal_time": when.isoformat(),
            "position_id": position_id,
            "symbol": BN,
            "price": 100,
        }
        self.history.enqueue_check(
            row, {"oi_5m": {"value": 500, "time_ms": 1798608000000}}
        )

    def read(self, name):
        return [
            json.loads(line) for line in (self.root / name).read_bytes().splitlines()
        ]

    async def test_legacy_recovery_clear_event_removes_recovery_id(self):
        state = self.load()
        state._append_order_event(
            {
                "type": "recovered",
                "symbol": BN,
                "side": "SHORT",
                "position_id": "old-id",
            }
        )
        state._append_order_event(
            {"type": "recovered", "symbol": BN, "side": None, "position_id": None}
        )
        restored = self.load()
        self.assertNotIn((BN, t.PositionSide.SHORT), restored.snapshot().recovery_ids)

    async def test_if_crash_after_resolution_then_replay_publishes_only_once(self):
        state = self.load()
        state.resolve_order(BN, durable=True, trade=self.event)
        for _ in range(2):
            state = self.load()
            await state.history.flush()
        state.save()
        await self.load().history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])

    async def test_incomplete_tail_and_write_error_keep_every_confirmed_trade_once(
        self,
    ):
        path = self.root / "trades" / "2026-12.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(json.dumps(self.event).encode() + b'\n{"execution_id":"broken')
        extra = dict(self.event, execution_id="new")
        self.history.enqueue_trade(self.event)
        self.history.enqueue_trade(extra)
        with (
            self.assertLogs(level="ERROR"),
            patch("trade_history.os.fsync", side_effect=OSError("disk")),
        ):
            await self.history.flush()
        await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event, extra])
        path.write_text(json.dumps(self.event), encoding="utf-8")
        self.history.enqueue_trade(extra)
        await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event, extra])

    async def test_prior_damage_does_not_prevent_later_fills(self):
        path = self.root / "trades" / "2026-12.jsonl"
        path.parent.mkdir(parents=True)
        original = json.dumps(self.event).encode() + b"\n{unreadable}\n"
        path.write_bytes(original)
        extra = dict(self.event, execution_id="second")
        for _ in range(2):
            history = self.load().history
            history.enqueue_trade(self.event)
            history.enqueue_trade(extra)
            with self.assertLogs(level="ERROR"):
                await history.flush()
        self.assertTrue(path.read_bytes().startswith(original))
        self.assertEqual(
            [json.loads(r) for r in path.read_bytes()[len(original) :].splitlines()],
            [extra],
        )

    async def test_nonfinite_metric_cannot_mask_valid_held_checks(self):
        row = {
            "position_id": "p",
            "symbol": BN,
            "signal_time": NOW.isoformat(),
            "price": 100,
        }
        self.history.enqueue_check(row, {"atr": float("nan"), "oi_5m": {"value": 10.1}})
        self.history.enqueue_check(
            row | {"price": 101}, {"atr": 1.5, "oi_5m": {"value": 10.1}}
        )
        await self.history.flush()
        first, second = self.read("market/2026-12-30.jsonl")
        self.assertIsNone(first["atr"])
        self.assertEqual(first["oi_5m"]["value"], 10.1)
        self.assertEqual((second["price"], second["atr"]), (101, 1.5))

    async def test_archive_exception_does_not_reopen_a_settled_order(self):
        state = self.load()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, BN, held(), 91),
            5,
            91,
            100,
            client_order_id="original",
        )
        state.remember_order(order, durable=True)
        with (
            patch.object(
                state.history, "enqueue_trade", side_effect=OSError("offline")
            ),
            self.assertLogs(level="ERROR"),
        ):
            state.resolve_order(BN, durable=True, trade=self.event)
        self.assertIsNone(state.pending_order(BN))
        state.save()
        restored = self.load()
        self.assertIsNone(restored.pending_order(BN))
        await restored.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])

    async def test_bad_extra_archive_value_does_not_block_order_recovery(self):
        state = self.load()
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, BN, held(), 91),
            5,
            91,
            100,
            client_order_id="original",
        )
        state.remember_order(order, durable=True)
        with self.assertLogs(level="ERROR"):
            state.resolve_order(
                BN, durable=True, trade=dict(self.event, exchange_order_id=object())
            )
        self.assertIsNone(state.pending_order(BN))
        restored = self.load()
        self.assertIsNone(restored.pending_order(BN))
        await restored.history.flush()
        [trade] = self.read("trades/2026-12.jsonl")
        self.assertEqual(trade["execution_id"], "original")
        self.assertIsNone(trade["exchange_order_id"])

    async def test_bad_history_metadata_cannot_block_good_records_or_orders(self):
        self.path.write_text(
            json.dumps(
                {
                    "UNWRITTEN_TRADES": [
                        {"execution_id": "bad", "confirmed_time": "not a date"},
                        {},
                        self.event,
                    ]
                }
            )
        )
        with self.assertLogs(level="ERROR"):
            state = self.load()
            await state.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])
        state.save()
        self.assertEqual(self.load().pending_symbols(), ())

    async def test_failed_market_write_resets_deltas_and_never_holds_up_trade(self):
        self.check()
        self.history.enqueue_trade(self.event)
        self.root.mkdir(parents=True)
        blocked = self.root / "market"
        blocked.write_text("not a directory")
        with self.assertLogs(level="ERROR"):
            await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])
        self.assertEqual(blocked.read_text(), "not a directory")
        blocked.unlink()
        self.check(NOW + dt.timedelta(minutes=1))
        await self.history.flush()
        rows = self.read("market/2026-12-30.jsonl")
        self.assertEqual(rows[0]["oi_5m"]["value"], 500)

    async def test_first_check_per_day_position_and_restart_carries_all_inputs(self):
        tomorrow = NOW + dt.timedelta(days=1)
        self.check()
        self.check(NOW + dt.timedelta(minutes=1))
        self.check(NOW + dt.timedelta(minutes=2), "replacement")
        self.check(tomorrow, "replacement")
        await self.history.flush()
        self.history = self.load().history
        self.check(tomorrow + dt.timedelta(minutes=1), "replacement")
        await self.history.flush()
        self.assertEqual(
            ["oi_5m" in r for r in self.read("market/2026-12-30.jsonl")],
            [True, False, True],
        )
        self.assertEqual(
            ["oi_5m" in r for r in self.read("market/2026-12-31.jsonl")], [True, True]
        )

    async def test_optional_archive_is_not_an_order_recovery_gate(self):
        for invalid in (None, 42, {}):
            with self.subTest(invalid=invalid), self.assertLogs(level="ERROR"):
                self.path.write_text(
                    json.dumps({"UNWRITTEN_TRADES": invalid, "POSITIONS": {}})
                )
                state = self.load()
                self.assertFalse(state.pending_symbols())

    async def test_old_pending_and_position_share_id_without_fabricating_an_open(self):
        state = self.load()
        original = held()
        state.apply(t.StatePatch(positions=((BN, original),)))
        order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, BN, original, 91),
            5,
            91,
            100,
            client_order_id="at-base",
        )
        state.remember_order(order)
        data = state.serialize()
        del data["POSITIONS"][BN]["position_id"]
        pending = data["PENDING_ORDERS"][BN]
        del pending["intent"]["position"]["position_id"]
        pending.pop("signal", None)
        pending.pop("quantity_step", None)
        self.path.write_text(json.dumps(data))
        state = self.load()
        first_id = state.snapshot().positions[BN].position_id
        self.assertEqual(first_id, state.pending_order(BN).intent.position.position_id)
        self.assertEqual(first_id, self.load().snapshot().positions[BN].position_id)
        state.save()
        self.assertEqual(first_id, self.load().snapshot().positions[BN].position_id)
        await state.history.flush()
        self.assertFalse(self.root.exists())

    async def test_cancellation_waits_for_the_inflight_batch(self):
        self.history.enqueue_trade(self.event)
        loop = asyncio.get_running_loop()
        writing = asyncio.Event()
        done = threading.Event()

        def block_flush(_):
            loop.call_soon_threadsafe(writing.set)
            if not done.wait(5):
                raise TimeoutError()

        with patch("trade_history.os.fsync", side_effect=block_flush):
            task = asyncio.create_task(self.history.flush())
            try:
                await asyncio.wait_for(writing.wait(), timeout=2)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    self.assertFalse(task.done())
            finally:
                done.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])
