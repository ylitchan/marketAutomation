import datetime as dt
from unittest.mock import AsyncMock, patch

from tests.fixtures.history import BN, NOW, HistoryCase, bars, held
from trading.domain.market import AccountPositions
from trading.domain.observation import Observation
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import OrderSide, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext


class FlatAccountTests(HistoryCase):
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
        patch = self.engine.strategy.positions_patch(
            AccountPositions(
                ({"symbol": BN, "positionSide": "SHORT", "entryPrice": "102"},)
            ),
            snapshot,
            NOW,
        )
        self.state.apply(patch)
        self.assertEqual(
            self.state.snapshot().recovery_ids[(BN, PositionSide.SHORT)], original_id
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
        self.data.positions_snapshot.return_value = AccountPositions(())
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        order = PreparedOrder(
            TradeIntent(ActionKind.CLOSE, BN, original, 112),
            1,
            112,
            102,
            client_order_id="at-still-pending",
        )
        self.state.remember_order(order, durable=True)
        self.data.positions_snapshot.return_value = AccountPositions(())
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.fetch_bars.return_value = bars()
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": 100}]
        )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        obs = Observation(
            name=BN,
            strategy=(StrategyTag.BD,),
            price=100,
            timestamp=NOW.timestamp(),
            side=OrderSide.SELL,
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        self.state.save()
        self.start()
        self.data.refresh = AsyncMock(return_value=True)
        self.data.positions_snapshot.return_value = AccountPositions(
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
        obs = Observation(
            name=BN,
            strategy=(StrategyTag.BZ,),
            price=115,
            timestamp=NOW.timestamp(),
            side=OrderSide.BUY,
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        self.state.save()
        self.gateway.positions = AsyncMock(return_value=[])
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        order = PreparedOrder(
            TradeIntent(ActionKind.CLOSE, BN, original, 85),
            2,
            85,
            100,
            client_order_id="at-await-close",
        )
        self.state.remember_order(order, durable=True)
        self.state.save()
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.query_order.side_effect = [
            {"status": "NEW"},
            {"status": "FILLED", "executedQty": "2", "avgPrice": "84.5"},
        ]
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.start()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
            self.engine.strategy.positions_patch(
                AccountPositions(tuple(rows)), self.state.snapshot(), NOW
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
        order = PreparedOrder(
            TradeIntent(ActionKind.CLOSE, BN, original, 85),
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
                self.engine.strategy.positions_patch(
                    AccountPositions(()), self.state.snapshot(), NOW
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
        self.data.positions_snapshot.side_effect = [AccountPositions(()), None]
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
            for kind in (ActionKind.OPEN, ActionKind.ADD):
                self.assertFalse(
                    await self.engine.execute_action(
                        TradeIntent(kind, BN, held(), 100), MarketContext(NOW)
                    )
                )
            prepare.assert_not_awaited()
            for symbol, kind in (("OTHER", ActionKind.ADD), (BN, ActionKind.CLOSE)):
                await self.engine.execute_action(
                    TradeIntent(kind, symbol, held(), 100), MarketContext(NOW)
                )
            self.assertEqual(prepare.await_count, 2)
            await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
            await self.engine.execute_action(
                TradeIntent(ActionKind.OPEN, BN, held(), 100), MarketContext(NOW)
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
            self.engine.strategy.positions_patch(
                AccountPositions(tuple(rows)), self.state.snapshot(), NOW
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
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        await self.flush()
        self.start()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
