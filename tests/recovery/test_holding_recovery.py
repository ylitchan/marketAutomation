import datetime as dt
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from tests.fixtures.history import BN, NOW, HistoryCase, bars, held
from trading.domain.market import AccountPositions
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import OIStop, OrderSide, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext
from trading.markets.binance.data import BinanceMarketData
from trading.state.state import TradingState


class HoldingRecoveryTests(HistoryCase):
    async def test_pending_order_keeps_submit_time_guards_over_older_snapshot(self):
        for kind in (ActionKind.ADD, ActionKind.CLOSE):
            with self.subTest(kind=kind):
                original = held(
                    entry_price=115 if kind == ActionKind.ADD else 100, tp_count=1
                )
                self.seed(original)
                self.state.save()
                tighter = original.model_copy(
                    update={
                        "stop_loss": 96,
                        "take_profit": 120,
                        "guard": OIStop(open_interest=179),
                    }
                )
                self.seed(tighter)
                intent = (
                    TradeIntent(kind, BN, tighter, 100, 10)
                    if kind == ActionKind.ADD
                    else TradeIntent(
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
                    PreparedOrder(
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
                self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
            PreparedOrder(
                TradeIntent(
                    ActionKind.OPEN,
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
            snapshot = AccountPositions(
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
                self.engine.strategy.positions_patch(
                    snapshot, self.state.snapshot(), NOW
                )
            )
            self.start()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        await self.process()
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        snapshot = AccountPositions(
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
            self.engine.strategy.positions_patch(snapshot, self.state.snapshot(), NOW)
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
        intent = TradeIntent(ActionKind.CLOSE, BN, pos, 95, 10, 0.7, "first")
        self.state.remember_order(
            PreparedOrder(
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
            self.engine.strategy.positions_patch(
                AccountPositions((row,)), self.state.snapshot(), NOW
            )
        )
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "0.7",
            "avgPrice": "95",
        }
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.state.save()
        self.start()
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions((row,)), self.state.snapshot(), NOW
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
            BN, bars(100), self.state.snapshot(), MarketContext(NOW)
        )
        self.assertEqual(decision.intent.position.close_reason, "止盈后价格止损")
        self.gateway.submit.assert_not_awaited()
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)

    async def test_orphan_profit_protection_also_survives_direct_symbol_recovery(self):
        previous = await self.recover_short()
        pos = self.state.snapshot().positions[BN]
        intent = TradeIntent(ActionKind.CLOSE, BN, pos, 95, 10, 0.7, "first")
        self.state.remember_order(
            PreparedOrder(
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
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
        self.pending_fill(ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(84)
        self.gateway.position_amount.return_value = (3, 100)
        self.gateway.submit.return_value = {"status": "REJECTED"}
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            ScanOutcome.PROCESSED,
        )
        self.gateway.submit.assert_awaited_once()
        self.start()
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()),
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
        self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.oi_5m.return_value = [{"sumOpenInterest": "80"}]
        self.gateway.position_amount.side_effect = [(6, 0), (5, 0)]
        self.gateway.submit.return_value = {"status": "EXPIRED", "executedQty": "1"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        snapshot = AccountPositions(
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
            self.engine.strategy.positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.dca_count, active.tp_count, active.take_profit),
            (103, 1, 0, 108),
        )
        self.data.oi_5m.return_value = [{"sumOpenInterest": 200}]
        decision = await self.engine.strategy.manage_position(
            BN, bars(106), self.state.snapshot(), MarketContext(NOW)
        )
        self.assertEqual(decision.intent.take_profit_stage, "first")
        self.gateway.submit.assert_awaited_once()

    async def test_short_unknown_cost_uses_first_target_on_full_threshold(self):
        pos = held(
            position_side=PositionSide.SHORT,
            strategy=(StrategyTag.BD,),
            take_profit=75,
            stop_loss=125,
            stop_atr_sign=1,
            guard=None,
        )
        self.seed(pos)
        self.state.remember_order(
            PreparedOrder(
                TradeIntent(ActionKind.ADD, BN, pos, 111, 6),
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.tp_count, active.take_profit, active.stop_loss), (1, 71.25, 90)
        )
        await self.flush()
        self.assertEqual(self.rows("trades")[-1]["take_profit_stage"], "first")
        self.gateway.submit.assert_awaited_once()

    async def test_orphan_add_recovers_known_dca_and_target_not_just_identity(self):
        previous, data = await self.restart_with_recovered_short_order(ActionKind.ADD)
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
            self.engine.strategy.positions_patch(
                AccountPositions((row,)), self.state.snapshot(), NOW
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
        self.pending_fill(ActionKind.CLOSE, stage="first")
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
            self.engine.strategy.positions_patch(
                AccountPositions(()),
                self.state.snapshot(),
                NOW + dt.timedelta(minutes=2),
            )
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )

    async def test_confirmed_flat_cooldown_wins_over_new_observation(self):
        self.long_observation()
        self.state.save()
        self.state.remember_order(
            PreparedOrder(
                TradeIntent(ActionKind.CLOSE, BN, held(), 84, 10),
                1,
                84,
                100,
                client_order_id="at-recovery-flat",
            ),
            durable=True,
        )
        self.start()
        self.gateway.position_amount.return_value = None
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertIsNotNone(self.state.pending_holding(BN))
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(return_value=[])
        self.data.fetch_bars.return_value = bars(102, 12)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIsNone(self.state.pending_holding(BN))
        self.assertTrue(
            self.state.snapshot()
            .observations[BN]
            .is_reopen_cooldown_active(NOW.timestamp() + 300)
        )
        self.gateway.submit.assert_not_awaited()

    async def test_conflict_after_add_rechecks_position_until_resolved(self):
        pos = held(entry_price=115)
        self.seed(pos)
        self.state.save()
        data = BinanceMarketData(self.gateway, Mock())
        data.cache.universe = (BN,)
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
                AccountPositions((long, short)),
                AccountPositions((short,)),
            ]
        )
        for minute in range(4):
            await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=minute))
        self.assertEqual(self.gateway.position_snapshot.await_count, 2)
        self.assertEqual(
            self.state.snapshot().positions[BN].position_side, PositionSide.SHORT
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
            update={"side": OrderSide.SELL, "strategy": (StrategyTag.BD,)}
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        pos = self.state.snapshot().positions[BN]
        intent = TradeIntent(ActionKind.CLOSE, BN, pos, 95, 10, 0.7, "first")
        self.state.remember_order(
            PreparedOrder(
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        snap = self.state.snapshot()
        self.assertFalse(self.state.can_increase(BN))
        self.assertNotIn(BN, snap.pending_holdings)
        self.assertEqual(snap.positions[BN].position_id, previous)
        self.assertEqual(snap.positions[BN].stop_loss, 98.5)
        self.state.apply(
            self.engine.strategy.positions_patch(AccountPositions(()), snap, NOW)
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )
        self.gateway.submit.assert_not_awaited()

    async def test_orphan_long_direct_recovery_checks_oi_immediately(self):
        pos = held(strategy=(StrategyTag.N,), entry_price=115)
        self.seed(pos)
        self.state.remember_recovery(BN, pos)
        intent = TradeIntent(ActionKind.ADD, BN, pos, 100, 10)
        self.state.remember_order(
            PreparedOrder(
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        order = PreparedOrder(
            TradeIntent(ActionKind.ADD, BN, held(), 90, 10),
            1,
            90,
            100,
            client_order_id="at-existing",
        )
        self.state.remember_order(order, durable=True)
        journal = Path(self.state.journal.filename)
        prior = journal.read_bytes()
        exists = os.path.exists

        def false_negative(path):
            return False if str(path) == str(journal) else exists(path)

        with patch.object(os.path, "exists", side_effect=false_negative):
            restored = TradingState("AUTOBN", self.path)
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
