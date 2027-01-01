import datetime
import unittest
from unittest.mock import AsyncMock, Mock

from trading.domain.decision import EntryConfirmation
from trading.domain.market import MarketBars
from trading.domain.observation import Observation
from trading.domain.order import (
    ActionKind,
    ExecutionResult,
    ExecutionStatus,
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
from trading.domain.state import StateSnapshot
from trading.markets.base import MarketContext
from trading.notifications import ashare, binance
from trading.strategy.autoa.strategy import AUTOA
from trading.strategy.autobn.strategy import AUTOBN

SYMBOL = "TEST"
NOW = datetime.datetime(2026, 9, 18, 10, tzinfo=datetime.UTC)
SAMPLE = (99, 101) * 7 + (100,)
FLAT = (100,) * 15


def bars(today=111, *, sample=SAMPLE, recent=(10,) * 4, price=105, previous=88):
    return MarketBars(
        times=tuple(range(20)),
        opens=(previous,) * 19 + (99,),
        highs=(previous + 10,) * 19 + (110,),
        lows=(previous - 10,) * 19 + (90,),
        closes=(previous,) * 19 + (price,),
        volumes=sample + recent + (today,),
    )


def watching(*tags, reference=None, price=95):
    obs = Observation(
        price=price,
        timestamp=NOW.timestamp() - 86400,
        side=OrderSide.SELL if StrategyTag.BD in tags else OrderSide.BUY,
        strategy=tags,
        name=SYMBOL,
        bz_reference_high=reference,
    )
    return StateSnapshot({}, {SYMBOL: obs})


class StockVolumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_bz_requires_upward_extreme_and_five_day_maximum(self):
        for quotes, expected in (
            (bars(10), False),
            (bars(100, sample=FLAT), False),
            (bars(101, sample=FLAT), True),
            (bars(110), False),
            (bars(111, recent=(112, 10, 10, 10)), False),
            (bars(111, recent=(111, 10, 10, 10)), True),
        ):
            with self.subTest(volumes=quotes.volumes):
                decision = await AUTOA(None).evaluate_signal(
                    SYMBOL, quotes, watching(), MarketContext(NOW)
                )
                obs = dict(decision.patch.observations)[SYMBOL]
                self.assertEqual(obs.strategy, (StrategyTag.BZ,) if expected else ())
                self.assertEqual(decision.intent is not None, expected)

    async def test_shrink_keeps_bz_low_and_n_requires_previous_low_below_reference(
        self,
    ):
        for reference, old_low, expected_low in ((78, 85, 85), (80, 95, 90)):
            with self.subTest(reference=reference):
                decision = await AUTOA(None).evaluate_signal(
                    SYMBOL,
                    bars(10),
                    watching(StrategyTag.BZ, reference=reference, price=old_low),
                    MarketContext(NOW),
                )
                obs = dict(decision.patch.observations)[SYMBOL]
                self.assertEqual(obs.bz_reference_high, reference)
                self.assertEqual(obs.price, expected_low)
                if reference == 78:
                    self.assertIsNone(decision.intent)
                else:
                    held = decision.intent.position
                    self.assertEqual(held.strategy, (StrategyTag.BZ, StrategyTag.N))
                    self.assertEqual(held.stop_loss, expected_low)


class StockExitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.held = AsharePosition(
            inventory=AshareInventory.initial(20260917),
            take_profit=109,
            stop_loss=90,
            stop_atr_sign=-1,
            position_side=PositionSide.LONG,
            entry_price=100,
            name=SYMBOL,
            date=20260917,
            strategy=(StrategyTag.BZ,),
            guard=VolumeStop(volume=10),
        )

    async def manage(self, held, price):
        decision = await AUTOA(None).manage_position(
            SYMBOL,
            bars(price=price),
            StateSnapshot({SYMBOL: held}, {}),
            MarketContext(NOW),
        )
        return decision.intent

    async def test_price_stop_then_full_and_first_profit_then_volume_stop(self):
        for price, stop, reason in (
            (109, 109, "初始止损"),
            (103, 103, "初始止损"),
            (109, 90, "止盈"),
            (103, 90, "首次止盈"),
            (102, 90, "成交量止损"),
        ):
            with self.subTest(price=price, stop=stop):
                intent = await self.manage(
                    self.held.model_copy(update={"stop_loss": stop}), price
                )
                self.assertEqual(intent.kind, ActionKind.CLOSE)
                self.assertEqual(intent.exit_reason, reason)
                self.assertEqual(intent.ratio, 1)

    async def test_five_percent_price_boundary_precedes_volume_exit(self):
        held = self.held.model_copy(
            update={"entry_price": 12.0, "take_profit": 14.4, "stop_loss": 11.0}
        )
        strategy = AUTOA(None)
        for price, reason in [
            (12.59, "成交量止损"),
            (12.60, "首次止盈"),
            (12.61, "首次止盈"),
        ]:
            with self.subTest(price=price):
                quotes = MarketBars(
                    tuple(range(20)),
                    (12.0,) * 20,
                    (12.7,) * 20,
                    (11.9,) * 20,
                    (12.0,) * 19 + (price,),
                    (10,) * 20,
                )
                decision = await strategy.manage_position(
                    SYMBOL,
                    quotes,
                    StateSnapshot({SYMBOL: held}, {}),
                    MarketContext(NOW),
                )
                self.assertEqual(decision.intent.exit_reason, reason)

    async def test_fractional_prices_at_each_first_profit_limit(self):
        for target, atr, trigger_cents in [
            (2.0, 0.1, 168),
            (1.69, 0.08, 163),
            (1.90, 0.04, 164),
        ]:
            held = self.held.model_copy(
                update={"entry_price": 1.60, "take_profit": target, "stop_loss": 1.0}
            )
            strategy = AUTOA(None)
            strategy.calculate_atr = Mock(return_value=atr)
            for delta in (-1, 0, 1):
                price = (trigger_cents + delta) / 100
                with self.subTest(target=target, price=price):
                    quotes = MarketBars(
                        tuple(range(20)),
                        (1.6,) * 20,
                        (1.7,) * 20,
                        (1.5,) * 20,
                        (1.6,) * 19 + (price,),
                        (10,) * 20,
                    )
                    decision = await strategy.manage_position(
                        SYMBOL,
                        quotes,
                        StateSnapshot({SYMBOL: held}, {}),
                        MarketContext(NOW),
                    )
                    self.assertEqual(
                        decision.intent.exit_reason,
                        "成交量止损" if delta < 0 else "首次止盈",
                    )

    async def test_volume_stop_precedes_add(self):
        held = self.held.model_copy(update={"entry_price": 110, "take_profit": 119})
        close = await self.manage(held, 99)
        self.assertEqual(close.exit_reason, "成交量止损")
        add = await self.manage(
            held.model_copy(update={"guard": VolumeStop(volume=9)}), 99
        )
        self.assertEqual(add.kind, ActionKind.ADD)

    async def test_only_full_profit_overrides_n_fixed_stop(self):
        held = self.held.model_copy(
            update={
                "strategy": (StrategyTag.BZ, StrategyTag.N),
                "stop_loss": 109,
                "stop_atr_sign": None,
            }
        )
        self.assertEqual((await self.manage(held, 109)).exit_reason, "止盈")
        self.assertEqual((await self.manage(held, 103)).exit_reason, "初始止损")


class SignalReturnTests(unittest.IsolatedAsyncioTestCase):
    async def test_stock_bz_and_n_use_distance_from_signal_to_target(self):
        for quotes, state, tag in (
            (bars(), watching(), StrategyTag.BZ),
            (bars(10), watching(StrategyTag.BZ, reference=80), StrategyTag.N),
        ):
            with self.subTest(tag=tag):
                decision = await AUTOA(None).evaluate_signal(
                    SYMBOL, quotes, state, MarketContext(NOW)
                )
                intent = decision.intent
                self.assertEqual(intent.position.strategy[-1], tag)
                self.assertEqual(intent.position.take_profit, 130)
                self.assertAlmostEqual(intent.signal_return, 25 / 105)
                self.assertIn("收益率:23.81%", ashare.signal_message(intent))

    async def binance_signal(self, quotes, tag):
        data = Mock()
        data.recovery_symbols.return_value = ()
        data.basis_rate = AsyncMock(return_value=0)
        strategy = AUTOBN(data)
        strategy.check_side = AsyncMock(return_value=EntryConfirmation(True))
        decision = await strategy.evaluate_signal(
            SYMBOL, quotes, watching(tag), MarketContext(NOW)
        )
        return decision.intent

    async def test_binance_signal_uses_close_but_order_message_uses_mark(self):
        for quotes, tag, side, target, rate, text in (
            (bars(), StrategyTag.BZ, PositionSide.LONG, 130, 25 / 105, "23.81%"),
            (
                bars(price=95, previous=112),
                StrategyTag.BD,
                PositionSide.SHORT,
                70,
                25 / 95,
                "26.32%",
            ),
        ):
            with self.subTest(side=side):
                intent = await self.binance_signal(quotes, tag)
                self.assertEqual(intent.position.position_side, side)
                self.assertEqual(intent.position.take_profit, target)
                self.assertAlmostEqual(intent.signal_return, rate)
                self.assertIn(f"收益率:{text}", binance.signal_message(intent))
                order = PreparedOrder(
                    intent,
                    quantity=1,
                    price=100,
                    entry_price=intent.price,
                    notional=100,
                    account_equity=1000,
                )
                result = ExecutionResult(ExecutionStatus.FILLED, original_quantity=1)
                message = binance.trade_message(order, result, intent.position)
                self.assertIn("委托价格：** 100", message.content)
                self.assertIn("收益率：** 30.00%", message.content)

    async def test_nonpositive_signal_price_has_zero_return(self):
        for price in (0, -1):
            with self.subTest(price=price):
                intent = await self.binance_signal(
                    bars(price=price, previous=112), StrategyTag.BD
                )
                self.assertEqual(intent.signal_return, 0)
