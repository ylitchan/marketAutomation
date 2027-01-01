import datetime as dt
from unittest.mock import AsyncMock, Mock, patch

from binance_common.errors import BadRequestError

from tests.fixtures.history import BN, NOW, HistoryCase, bars, held
from trading.domain.market import AccountPositions
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import OrderSide, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.engine.scanner import ScanOutcome
from trading.history import projection
from trading.markets.base import MarketContext
from trading.markets.binance.data import BinanceMarketData


class PositionCostTests(HistoryCase):
    async def test_unknown_add_cost_blocks_more_adds_until_verified_after_restart(self):
        order = self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        data = BinanceMarketData(self.gateway, Mock())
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
                AccountPositions(
                    ({"symbol": BN, "positionSide": "LONG", "entryPrice": "0"},)
                ),
                AccountPositions(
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
        self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.oi_5m.return_value = [{"sumOpenInterest": "80"}]
        for price, reason in ((85, "初始止损"), (100, "OI止损")):
            with self.subTest(price=price):
                decision = await self.engine.strategy.manage_position(
                    BN, bars(price), self.state.snapshot(), MarketContext(NOW)
                )
                self.assertEqual(decision.intent.position.close_reason, reason)
                self.assertEqual(decision.intent.kind, ActionKind.CLOSE)
                self.assertTrue(decision.inputs.exit_only)
        self.gateway.submit.assert_not_awaited()

    async def test_cost_repair_uses_fill_atr_once_even_after_failed_resolution(self):
        order = self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = (2, 0)
        await self.fail_first_resolution()
        self.state.save()
        self.start()
        self.gateway.position_amount.return_value = (2, 103)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.take_profit, active.dca_count), (103, 108, 1)
        )
        self.assertEqual(active.position_id, order.intent.position.position_id)
        decision = await self.engine.strategy.manage_position(
            BN, bars(100), self.state.snapshot(), MarketContext(NOW)
        )
        self.assertFalse(decision.inputs.exit_only)
        await self.flush()
        [first] = self.rows("trades")
        self.assertIsNone(first["average_price"])
        self.gateway.submit.assert_not_awaited()

    async def test_unknown_cost_preserves_short_rails_until_verified_and_replayed(self):
        pos = held(
            position_side=PositionSide.SHORT,
            strategy=(StrategyTag.BD,),
            take_profit=75,
            stop_loss=125,
            stop_atr_sign=1,
            guard=None,
        )
        self.seed(pos)
        self.long_observation()
        order = PreparedOrder(
            TradeIntent(ActionKind.ADD, BN, pos, 111, 6),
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.state.save()
        self.start()
        snapshot = self.state.snapshot()
        self.assertEqual(snapshot.positions[BN].take_profit, 75)
        strategy = self.engine.strategy
        strategy.check_side = AsyncMock()
        context = MarketContext(NOW)
        self.assertIsNone(
            (await strategy.reversal_signal(BN, bars(101), snapshot, context)).intent
        )
        strategy.check_side.assert_not_awaited()
        self.assertIsNone(
            (await strategy.manage_position(BN, bars(95), snapshot, context)).intent
        )
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.return_value = AccountPositions(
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
        self.pending_fill(ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = None
        await self.process()
        for minute, rows in enumerate(
            [({"symbol": BN, "positionSide": "LONG", "entryPrice": 100},), ()]
        ):
            self.start()
            self.data.bootstrap = AsyncMock()
            self.data.positions_snapshot.return_value = AccountPositions(rows)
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
            PreparedOrder(
                TradeIntent(ActionKind.CLOSE, BN, pos, 84, 10),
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.state.save()
        self.start()
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )
        self.assertFalse(self.state.can_increase(BN))
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [
            AccountPositions((), frozenset({BN})),
            AccountPositions(()),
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
        self.pending_fill(ActionKind.CLOSE)
        self.gateway.position_amount.return_value = None
        await self.fail_first_resolution()
        self.gateway.query_order.side_effect = BadRequestError("missing", -2013)
        self.gateway.confirm_no_exposure = AsyncMock(return_value=True)
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        for observed in (OrderSide.SELL, OrderSide.BUY):
            with self.subTest(observed=observed):
                pos = held(
                    position_side=PositionSide.SHORT,
                    strategy=(StrategyTag.BD,),
                    stop_loss=125,
                    take_profit=75,
                    stop_atr_sign=1,
                )
                self.seed(pos)
                obs = self.long_observation()
                if observed == OrderSide.SELL:
                    obs = obs.model_copy(
                        update={"side": observed, "strategy": (StrategyTag.BD,)}
                    )
                    self.state.apply(StatePatch(observations=((BN, obs),)))
                self.state.remember_order(
                    PreparedOrder(
                        TradeIntent(ActionKind.CLOSE, BN, pos, 126, 10),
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
                self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
                self.start()
                self.data.refresh = AsyncMock(return_value=True)
                self.data.positions_snapshot.return_value = AccountPositions(())
                _, update = await self.engine.strategy.refresh_universe(
                    NOW, self.state.snapshot()
                )
                self.state.apply(update)
                self.start()
                self.assertEqual(
                    self.state.snapshot().observations.get(BN),
                    obs if observed == OrderSide.BUY else None,
                )
                self.gateway.submit.assert_not_awaited()

    async def test_receipt_verified_residual_before_lookup_failure_cannot_cool_later_flat(
        self,
    ):
        await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().pending_holdings)
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 103)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.assertIsNone(
            self.state.snapshot().observations[BN].earliest_open_timestamp
        )
        self.gateway.submit.assert_not_awaited()

    async def test_pending_open_keeps_matched_entry_across_another_restart(self):
        pos = held()
        order = PreparedOrder(
            TradeIntent(
                ActionKind.OPEN, BN, pos, 100, 10, observation=self.long_observation()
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
        self.engine.strategy.data = BinanceMarketData(self.gateway, Mock())
        snap = AccountPositions(
            ({"symbol": BN, "positionSide": "LONG", "entryPrice": "101"},)
        )
        self.state.apply(
            self.engine.strategy.positions_patch(snap, self.state.snapshot(), NOW)
        )
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.start()
        self.state.save()
        self.start()
        self.assertFalse(self.state.snapshot().positions)
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 101)
        self.gateway.position_amount.assert_not_awaited()
        self.gateway.submit.assert_not_awaited()

    async def test_later_profit_target_supersedes_unknown_add_cost_repair(self):
        self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(126)
        self.gateway.position_amount.side_effect = [(10, 103), (3, 103)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        after = self.state.snapshot().positions[BN]
        self.assertEqual(
            (after.tp_count, after.entry_price, after.stop_loss), (1, 103, 114.5)
        )
        self.assertAlmostEqual(after.take_profit, 132.3)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(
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
        self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(126)
        self.gateway.position_amount.side_effect = [(10, 0), None]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(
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

    async def test_open_recheck_does_not_replace_valid_cost_with_bad_data(self):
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
                client_order_id="at-cost-recheck",
            ),
            durable=True,
        )
        self.start()
        for entry in (101, 0):
            snapshot = AccountPositions(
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
                self.engine.strategy.positions_patch(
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
        await self.simulate_interrupted_receipt(ActionKind.ADD)
        snapshot = AccountPositions(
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
            self.engine.strategy.positions_patch(snapshot, self.state.snapshot(), NOW)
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

    async def test_archive_projection_cannot_set_account_evidence(self):
        self.pending_fill(ActionKind.ADD)
        project = projection.trade_event

        def without_size(*args):
            record = project(*args)
            record.pop("remaining_quantity")
            return record

        self.gateway.position_amount.side_effect = [(2, 103), (3, 0)]
        with patch.object(projection, "trade_event", side_effect=without_size):
            await self.fail_first_resolution()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 1)
        self.gateway.submit.assert_not_awaited()

    async def test_retry_uses_last_verified_size_not_first_archived_fill(self):
        order = self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.side_effect = [(2, 103), (3, 101), (2, 0)]
        await self.fail_first_resolution()
        await self.fail_first_resolution()
        self.state.save()
        self.start()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        position = self.state.snapshot().positions[BN]
        self.assertEqual(
            (position.position_id, position.dca_count),
            (order.intent.position.position_id, 1),
        )
        decision = await self.engine.strategy.manage_position(
            BN, bars(90.5), self.state.snapshot(), MarketContext(NOW)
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
        self.pending_fill(ActionKind.ADD)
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.assertFalse(self.state.pending_symbols())
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 1)
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)
        self.gateway.submit.assert_not_awaited()

    async def test_changed_residual_does_not_apply_stale_first_profit_protection(self):
        await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        self.apply_live_holding(2, 101)
        self.start()
        self.gateway.position_amount.return_value = (3, 0)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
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
        await self.simulate_interrupted_receipt(ActionKind.CLOSE, stage="first")
        self.apply_live_holding(2, 101)
        self.start()
        self.gateway.position_amount.return_value = (3, 96)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        position = self.state.snapshot().positions[BN]
        self.assertEqual(
            (position.entry_price, position.stop_loss, position.tp_count), (96, 103, 1)
        )
        self.assertTrue(self.state.can_increase(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_changed_size_waits_for_cost_after_open_resolution_failure(self):
        intent = TradeIntent(
            ActionKind.OPEN, BN, held(), 100, 10, observation=self.long_observation()
        )
        order = PreparedOrder(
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertFalse(self.state.can_increase(BN))
        self.apply_live_holding(3, 97)
        self.start()
        self.assertTrue(self.state.can_increase(BN))
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 97)
        self.gateway.submit.assert_not_awaited()

    async def test_close_known_cost_survives_unknown_residual_after_pending_add(self):
        self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        self.start()
        self.data.fetch_bars.return_value = bars(80)
        self.gateway.position_amount.side_effect = [(10, 103), None]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "5"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual((active.entry_price, active.take_profit), (103, 108))
        self.assertFalse(self.state.can_increase(BN))
        self.gateway.submit.assert_awaited_once()

    async def test_cost_wait_does_not_skip_missing_oi_stop_repair(self):
        self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        await self.process()
        active = self.state.snapshot().positions[BN]
        self.seed(active.model_copy(update={"guard": None}))
        self.data.oi_5m.return_value = [{"sumOpenInterest": "80"}]
        decision = await self.engine.strategy.manage_position(
            BN, bars(100), self.state.snapshot(), MarketContext(NOW)
        )
        self.assertTrue(decision.inputs.exit_only)
        self.assertEqual(decision.intent.position.close_reason, "OI止损")
        self.gateway.submit.assert_not_awaited()
