import asyncio
import datetime as dt
from unittest.mock import AsyncMock, Mock, patch

from tests.fixtures.history import BN, NOW, HistoryCase, bars, held
from trading.domain.market import AccountPositions, OIReading
from trading.domain.observation import Observation
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import OrderSide, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.engine import engine
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext
from trading.markets.binance.data import BinanceMarketData


class ReconciliationTests(HistoryCase):
    async def test_recovered_add_failed_lookup_does_not_use_preorder_cost(self):
        original, data = await self.restart_with_recovered_short_order(ActionKind.ADD)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            ScanOutcome.PROCESSED,
        )
        active = self.state.snapshot().positions[BN]
        self.assertEqual((active.entry_price, active.position_id), (105, original))
        self.gateway.submit.assert_not_awaited()
        self.gateway.positions.assert_awaited_once_with(BN)

    async def test_recovered_add_cancel_stays_in_recovery(self):
        previous, data = await self.restart_with_recovered_short_order(ActionKind.ADD)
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
        previous, data = await self.restart_with_recovered_short_order(ActionKind.CLOSE)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        _, data = await self.restart_with_recovered_short_order(ActionKind.CLOSE)
        obs = self.long_observation().model_copy(
            update={"side": OrderSide.SELL, "strategy": (StrategyTag.BD,)}
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        await self.process()
        self.assertIn(BN, data.recovery_symbols())
        self.gateway.positions.return_value = []
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        previous, data = await self.restart_with_recovered_short_order(ActionKind.CLOSE)
        await self.process()
        self.gateway.positions.return_value = [
            {"symbol": BN, "positionSide": "SHORT", "entryPrice": "0"}
        ]
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.start()
        self.assertNotIn(BN, self.state.snapshot().pending_holdings)
        self.assertEqual(
            self.state.snapshot().recovery_ids[BN, PositionSide.SHORT], previous
        )
        self.gateway.submit.assert_not_awaited()

    async def test_reconfirmed_open_preserves_more_recent_account_entry(self):
        obs = self.long_observation()
        pos = held()
        order = PreparedOrder(
            TradeIntent(ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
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
            self.engine.strategy.positions_patch(
                AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": "101"},)
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.gateway.submit.assert_not_awaited()

    async def test_ended_close_does_not_attribute_other_exposure_to_old_fill(self):
        order = self.pending_fill(ActionKind.CLOSE)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (2, 77)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        obs = Observation(
            name=BN,
            price=102,
            timestamp=NOW.timestamp() - 100,
            side=OrderSide.SELL,
            strategy=(StrategyTag.BD,),
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        self.data.fetch_bars.return_value = bars(99)
        self.data.bd_oi_windows = AsyncMock(return_value=(OIReading(80), (100,)))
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.gateway.submit.assert_awaited_once()
        self.gateway.positions.assert_not_awaited()
        self.assertNotIn(BN, self.state.snapshot().positions)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual((trade["action"], trade["quantity"]), ("CLOSE", 1))

    async def test_previous_month_complete_tail_is_published_before_deduplication(self):
        order = self.pending_fill(ActionKind.CLOSE)
        with patch.object(engine, "market_time", side_effect=lambda n=None: n or NOW):
            self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        order = await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        snapshot = AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": 102},)
        )
        self.state.apply(
            self.engine.strategy.positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.gateway.position_amount.return_value = (1, 102)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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

    async def test_both_journal_writes_fail_after_zero_add_snapshot_saves_actual_state(
        self,
    ):
        order = self.pending_fill(ActionKind.ADD)
        append = self.state._append_order_event

        def write(event):
            if event["type"] in ("resolved", "pending"):
                raise OSError("disk after receipt")
            append(event)

        with (
            patch.object(self.state, "_append_order_event", side_effect=write),
            self.assertLogs(level="ERROR"),
        ):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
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
        order = PreparedOrder(
            TradeIntent(ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
            1,
            100,
            100,
            account_equity=1000,
            notional=100,
            client_order_id="at-cost",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.engine.strategy.data = BinanceMarketData(self.gateway, Mock())
        snap = AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": "101"},)
        )
        self.state.apply(
            self.engine.strategy.positions_patch(snap, self.state.snapshot(), NOW)
        )
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "100.7",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
                TradeIntent(ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
                MarketContext(NOW),
            )
        )
        self.start()
        self.assertNotEqual(old, pos.position_id)
        snapshot = AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": 101},)
        )
        self.state.apply(
            self.engine.strategy.positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.assertEqual(
            self.state.snapshot().positions[BN].position_id, pos.position_id
        )
        self.assertNotIn((BN, PositionSide.SHORT), self.state.snapshot().recovery_ids)
        self.start()
        self.assertEqual(
            self.state.snapshot().positions[BN].position_id, pos.position_id
        )
        self.gateway.submit.assert_awaited_once()

    async def test_confirmed_profit_then_cancel_then_flat_enforces_cooldown(self):
        self.long_observation()
        self.pending_fill(ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.start()
        self.state.save()
        self.start()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = AccountPositions(())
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
        self.pending_fill(ActionKind.CLOSE)
        self.gateway.position_amount.return_value = None
        await self.fail_first_resolution()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = AccountPositions(())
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
        self.pending_fill(ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [
            AccountPositions(
                ({"symbol": BN, "positionSide": "LONG", "entryPrice": 100},)
            ),
            AccountPositions(()),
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
