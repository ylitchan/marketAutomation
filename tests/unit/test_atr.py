import datetime as dt
import unittest
from dataclasses import replace

from trading.clock import MARKET_TIMEZONE
from trading.domain.market import MarketBars
from trading.domain.position import (
    AshareInventory,
    AsharePosition,
    PositionSide,
    StrategyTag,
)
from trading.domain.state import StateSnapshot
from trading.markets.base import MarketContext
from trading.strategy.autoa.strategy import AUTOA
from trading.strategy.autobn.strategy import AUTOBN


def daily_bars(widths):
    n = len(widths)
    return MarketBars(
        times=tuple(range(n)),
        opens=(100.0,) * n,
        highs=tuple(100 + width / 2 for width in widths),
        lows=tuple(100 - width / 2 for width in widths),
        closes=(100.0,) * n,
        volumes=(10.0,) * n,
    )


class WilderTests(unittest.TestCase):
    def test_shock_survives_leaving_the_recent_window(self):
        bars = daily_bars([2] * 14 + [9] + [2] * 5)
        self.assertAlmostEqual(AUTOA(None).calculate_atr(bars), 2.458752)
        self.assertAlmostEqual(AUTOBN(None).calculate_atr(bars), 2 + (6 / 7) ** 5)

    def test_seed_uses_previous_close_and_needs_a_whole_period(self):
        for strategy, period in ((AUTOA(None), 5), (AUTOBN(None), 7)):
            with self.subTest(market=strategy.MARKET):
                self.assertEqual(strategy.calculate_atr(daily_bars([2] * period)), 0)
                bars = daily_bars([2] * (period + 1))
                # 前收低于次日最低价，真实波幅应包括跳空部分。
                gap = replace(
                    bars,
                    opens=(95,) + bars.opens[1:],
                    highs=(96,) + bars.highs[1:],
                    lows=(94,) + bars.lows[1:],
                    closes=(95,) + bars.closes[1:],
                )
                self.assertEqual(
                    strategy.calculate_atr(gap), (6 + 2 * (period - 1)) / period
                )
                self.assertEqual(strategy.calculate_atr(daily_bars([40] * 20)), 10)


class StockProtectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_smoothed_range_sets_the_bz_rail_and_n_add_threshold(self):
        bars = daily_bars([2] * 14 + [9] + [2] * 5)
        holding = AsharePosition(
            inventory=AshareInventory.initial(20261229),
            name="测试",
            position_side=PositionSide.LONG,
            entry_price=102.25,
            stop_loss=85,
            take_profit=130,
            stop_atr_sign=-1,
            date=20261229,
            strategy=(StrategyTag.BZ,),
        )
        context = MarketContext(dt.datetime(2026, 12, 30, 10, tzinfo=MARKET_TIMEZONE))
        for tags, stop in [((StrategyTag.BZ,), 97.541248), ((StrategyTag.N,), 85)]:
            with self.subTest(tags=tags):
                held = holding.model_copy(update={"strategy": tags})
                result = await AUTOA(None).manage_position(
                    "600000", bars, StateSnapshot({"600000": held}, {}), context
                )
                self.assertIsNone(result.intent)
                self.assertAlmostEqual(result.inputs.atr, 2.458752)
                updated = dict(result.patch.positions)["600000"]
                self.assertAlmostEqual(updated.stop_loss, stop)
                self.assertAlmostEqual(updated.take_profit, 107.376256)
