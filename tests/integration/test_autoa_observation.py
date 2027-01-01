import datetime
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from trading.domain.market import MarketBars
from trading.domain.observation import Observation
from trading.domain.order import (
    ActionKind,
    AshareIntent,
    ExecutionResult,
    ExecutionStatus,
    OrderSignal,
    PreparedOrder,
)
from trading.domain.position import (
    AshareInventory,
    AsharePosition,
    OrderSide,
    PositionSide,
    StrategyTag,
    VolumeStop,
)
from trading.domain.state import StatePatch, StateSnapshot
from trading.engine.engine import TradingEngine
from trading.markets.ashare.executor import AshareExecutor
from trading.markets.base import MarketContext
from trading.state.state import TradingState
from trading.strategy.autoa.strategy import AUTOA

SYMBOL = "600000"
NOW = datetime.datetime(2026, 9, 18, 12, 0, tzinfo=datetime.UTC)


def make_observation(*, strategy=(StrategyTag.BZ, StrategyTag.N)):
    return Observation(
        price=90.0,
        timestamp=NOW.timestamp() - 86400,
        side=OrderSide.BUY,
        strategy=strategy,
        name="测试标的",
        bz_reference_high=123.4,
        earliest_open_timestamp=NOW.timestamp() + 3600,
    )


def make_position(*, strategy=(StrategyTag.BZ, StrategyTag.N)):
    return AsharePosition(
        inventory=AshareInventory.initial(20260917),
        take_profit=110.0,
        stop_loss=80.0,
        position_side=PositionSide.LONG,
        entry_price=100.0,
        name="测试标的",
        date=20260917,
        strategy=strategy,
    )


class AUTOARailTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.strategy = AUTOA(Mock())
        self.bz = (StrategyTag.BZ,)
        self.held = make_position(strategy=self.bz).model_copy(
            update={"take_profit": 130}
        )

    @staticmethod
    def bars(price, mid=100):
        return MarketBars(
            tuple(range(20)),
            (75,) * 19 + (90,),
            (85,) * 19 + (mid + 20,),
            (70,) * 19 + (mid - 20,),
            (80,) * 19 + (price,),
            tuple(range(1, 20)) + (1000,),
        )

    async def manage(self, held, price, mid=100, *, exit_only=False):
        return await self.strategy.manage_position(
            SYMBOL,
            self.bars(price, mid),
            StateSnapshot({SYMBOL: held}, {SYMBOL: make_observation(strategy=self.bz)}),
            MarketContext(now=NOW, exit_only=exit_only),
        )

    async def test_open_strict_boundary_and_fixed_sign_after_reload(self):
        for price, sign, stop in ((109, -1, 90), (110, -1, 90), (115, 1, 110)):
            with self.subTest(price=price), tempfile.TemporaryDirectory() as tmp:
                obs = make_observation(strategy=self.bz).model_copy(
                    update={"earliest_open_timestamp": None}
                )
                decision = await self.strategy.evaluate_signal(
                    SYMBOL,
                    self.bars(price),
                    StateSnapshot({}, {SYMBOL: obs}),
                    MarketContext(now=NOW - datetime.timedelta(days=1)),
                )
                held = decision.intent.position
                self.assertEqual(
                    (held.stop_loss, held.stop_atr_sign, held.take_profit),
                    (stop, sign, 130),
                )
                self.assertEqual(held.guard.volume, 8)
                state = TradingState("AUTOA", f"{tmp}/state.json")
                Path(state.filename).write_text("{}", encoding="utf-8")
                state.load()
                state.apply(StatePatch(positions=((SYMBOL, held),)))
                state.save()
                state.load()
                held = state.snapshot().positions[SYMBOL]
                check = await self.manage(held, 112, 103, exit_only=True)
                updated = dict(check.patch.positions)[SYMBOL]
                self.assertEqual(updated.stop_atr_sign, sign)
                self.assertAlmostEqual(updated.stop_loss, 103 + sign * 10.3)
                if sign == 1:
                    self.assertEqual(check.intent.exit_reason, "移动止损(轨道)")
                    self.assertEqual(check.intent.position.stop_loss, updated.stop_loss)
                else:
                    self.assertIsNone(check.intent)
                    later = await self.manage(updated, 112, 98)
                    self.assertEqual(
                        dict(later.patch.positions)[SYMBOL].stop_loss, updated.stop_loss
                    )

    async def test_legacy_stop_precedes_add_volume_and_profit(self):
        for price, mid in ((89, 100), (130, 145)):
            held = self.held.model_copy(update={"guard": VolumeStop(volume=19)})
            check = await self.manage(held, price, mid)
            self.assertEqual(check.intent.exit_reason, "移动止损(轨道)")
            self.assertEqual(check.intent.position.stop_atr_sign, -1)
            self.assertEqual(check.intent.ratio, 1)
            self.assertIn(SYMBOL, dict(check.patch.observations))

    async def test_add_inherits_tightened_rail(self):
        check = await self.manage(self.held, 89, 95)
        self.assertEqual(check.intent.kind, ActionKind.ADD)
        executor = AshareExecutor()
        result = await executor.submit(await executor.prepare(check.intent))
        added = self.strategy.position_after_add(check.intent, result)
        self.assertEqual((added.stop_loss, added.stop_atr_sign), (85.5, -1))
        self.assertEqual(added.entry_price, 94.5)

    async def test_decay_and_no_rail_change_for_n(self):
        for held in (
            self.held,
            make_position().model_copy(update={"take_profit": 130}),
        ):
            check = await self.manage(held, 100)
            updated = dict(check.patch.positions)[SYMBOL]
            self.assertAlmostEqual(updated.take_profit, 129.97)
            self.assertEqual(
                updated.stop_loss, 80 if StrategyTag.N in held.strategy else 90
            )
        n = make_position().model_copy(update={"stop_loss": 110})
        check = await self.manage(n, 110)
        self.assertEqual(check.intent.exit_reason, "止盈")

    async def test_market_exceptions_and_volume_boundary(self):
        today = self.held.model_copy(
            update={"date": 20260918, "inventory": AshareInventory.initial(20260918)}
        )
        check = await self.manage(today, 89)
        self.assertIsNone(check.intent)
        self.assertFalse(check.patch.positions)
        guard = VolumeStop(volume=19)
        check = await self.manage(self.held.model_copy(update={"guard": guard}), 100)
        self.assertEqual(check.intent.exit_reason, "成交量止损")
        check = await self.manage(
            make_position().model_copy(update={"guard": guard}), 90
        )
        self.assertIsNone(check.intent)
        updated = dict(check.patch.positions)[SYMBOL]
        self.assertEqual(updated.stop_loss, 80)
        self.assertIsNone(updated.stop_atr_sign)
        self.strategy.calculate_atr = Mock(return_value=0)
        check = await self.manage(self.held, 80)
        self.assertEqual(check.intent.position.stop_loss, 80)
        self.assertEqual(check.intent.exit_reason, "初始止损")


class AUTOAObservationCloseTests(unittest.TestCase):
    def setUp(self):
        self.strategy = AUTOA(Mock())
        self.position = make_position()
        self.intent = AshareIntent(
            ActionKind.CLOSE,
            SYMBOL,
            self.position,
            105.0,
            trading_day=20260918,
            exit_reason="首次止盈",
        )

    def test_full_close_removes_n_and_preserves_observation_state(self):
        observation = make_observation(
            strategy=(
                StrategyTag.BZ,
                StrategyTag.N,
                StrategyTag.DCA,
            )
        )
        state = StateSnapshot({}, {SYMBOL: observation})

        result = self.strategy.observation_after_close(self.intent, state, NOW)

        self.assertEqual(
            result.strategy,
            (StrategyTag.BZ, StrategyTag.DCA),
        )
        self.assertEqual(result.price, observation.price)
        self.assertEqual(result.timestamp, observation.timestamp)
        self.assertEqual(result.side, observation.side)
        self.assertEqual(result.name, observation.name)
        self.assertEqual(result.bz_reference_high, observation.bz_reference_high)
        self.assertIsNone(result.earliest_open_timestamp)
        self.assertEqual(result.reopen_pending_date, "2026-09-18")

    def test_full_close_without_n_is_unchanged_except_cooldown(self):
        observation = make_observation(strategy=(StrategyTag.BZ,))
        state = StateSnapshot({}, {SYMBOL: observation})

        result = self.strategy.observation_after_close(self.intent, state, NOW)

        self.assertEqual(result.strategy, observation.strategy)
        self.assertIsNone(result.earliest_open_timestamp)
        self.assertEqual(result.reopen_pending_date, "2026-09-18")

    def test_missing_observation_keeps_empty_fallback_strategy(self):
        state = StateSnapshot({}, {})

        result = self.strategy.observation_after_close(self.intent, state, NOW)

        self.assertEqual(result.strategy, ())
        self.assertEqual(result.price, self.intent.price)
        self.assertEqual(result.name, self.position.name)
        self.assertEqual(result.reopen_pending_date, "2026-09-18")


class AUTOAObservationCloseEngineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "state.json"
        path.write_text("{}", encoding="utf-8")
        self.state = TradingState("AUTOA", path)
        self.state.load()
        self.strategy = AUTOA(Mock())
        self.executor = Mock()
        self.executor.REQUIRES_ORDER_JOURNAL = False
        self.executor.complete_result = AsyncMock(
            side_effect=lambda order, result: result
        )
        self.engine = TradingEngine(
            self.strategy,
            self.executor,
            self.state,
            Mock(),
            Mock(),
            Mock(),
        )
        self.position = make_position()
        self.observation = make_observation().model_copy(
            update={"earliest_open_timestamp": NOW.timestamp() - 2 * 86400}
        )
        self.intent = AshareIntent(
            ActionKind.CLOSE,
            SYMBOL,
            self.position,
            105.0,
            trading_day=20260918,
            exit_reason="首次止盈",
        )
        self.order = PreparedOrder(
            intent=self.intent,
            quantity=100,
            price=105.0,
            entry_price=100.0,
            signal=OrderSignal(signal_time=NOW, strategy_version=None),
        )
        self.context = MarketContext(now=NOW)

    def seed(self):
        self.state.apply(
            StatePatch(
                positions=((SYMBOL, self.position),),
                observations=((SYMBOL, self.observation),),
            )
        )

    async def finish(self, result):
        self.seed()
        await self.engine._finish_execution(
            self.order, result, self.context, notify=False
        )
        return self.state.snapshot()

    async def test_confirmed_full_close_removes_n_from_observation(self):
        snapshot = await self.finish(
            ExecutionResult(
                status=ExecutionStatus.FILLED,
                quantity=100,
                price=105.0,
                executed_quantity=100,
                fill_price=105.0,
                entry_price=100.0,
                original_quantity=100,
                remaining_quantity=0,
            )
        )

        self.assertNotIn(SYMBOL, snapshot.positions)
        self.assertEqual(
            snapshot.observations[SYMBOL].strategy,
            (StrategyTag.BZ,),
        )

    async def test_failed_close_keeps_n(self):
        snapshot = await self.finish(ExecutionResult(status=ExecutionStatus.FAILED))

        self.assertIn(SYMBOL, snapshot.positions)
        self.assertEqual(
            snapshot.observations[SYMBOL].strategy,
            (StrategyTag.BZ, StrategyTag.N),
        )

    async def test_unknown_close_keeps_n(self):
        snapshot = await self.finish(ExecutionResult(status=ExecutionStatus.UNKNOWN))

        self.assertIn(SYMBOL, snapshot.positions)
        self.assertEqual(
            snapshot.observations[SYMBOL].strategy,
            (StrategyTag.BZ, StrategyTag.N),
        )

    async def test_partial_close_keeps_n(self):
        snapshot = await self.finish(
            ExecutionResult(
                status=ExecutionStatus.FILLED,
                quantity=50,
                price=105.0,
                executed_quantity=50,
                fill_price=105.0,
                entry_price=100.0,
                ratio=0.5,
                original_quantity=100,
                remaining_quantity=50,
            )
        )

        self.assertIn(SYMBOL, snapshot.positions)
        self.assertEqual(
            snapshot.observations[SYMBOL].strategy,
            (StrategyTag.BZ, StrategyTag.N),
        )


if __name__ == "__main__":
    unittest.main()
