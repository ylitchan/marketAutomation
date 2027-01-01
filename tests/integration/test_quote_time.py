import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

from tests.fixtures.history import BN, NOW, A, bars, stock_position
from trading.domain.position import VolumeStop
from trading.domain.state import StateSnapshot
from trading.markets.ashare.data import AshareMarketData
from trading.markets.base import MarketContext
from trading.markets.binance.data import BinanceMarketData
from trading.strategy.autoa.strategy import AUTOA
from trading.strategy.autobn.strategy import AUTOBN


class QuoteTimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_time_is_not_the_lunch_scan_time(self):
        data = AshareMarketData(Mock(), Mock())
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
        result = await data.fetch_bars(A, MarketContext(now))
        self.assertEqual(
            result.quote_ms, int(now.replace(hour=11, minute=30).timestamp() * 1000)
        )
        self.assertEqual((result.price, result.volumes[-2:]), (100.2, (1200, 1300)))
        data._quote_payload.assert_awaited_once_with(A)

    async def test_price_and_event_time_are_from_same_update_after_history_fetch(self):
        data = BinanceMarketData(Mock(), Mock())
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
        data.gateway.clock.now_ms.return_value = ms
        result = await data.fetch_bars(BN, MarketContext(NOW))
        self.assertEqual(
            (result.quote_ms, result.price, result.volumes[-1]), (ms, 102, 2000)
        )
        data.gateway.call.assert_awaited_once()

    async def test_lunch_same_quote_keeps_decaying_target(self):
        strategy = AUTOA(None)
        quote = int(NOW.replace(hour=11, minute=30).timestamp() * 1000)
        sample = replace(bars(100, 150), quote_ms=quote, volumes=(150.0,) * 30)
        position = stock_position(name=A, guard=VolumeStop(volume=100), take_profit=112)
        for minute, target in [(0, 111.988), (1, 111.976012)]:
            decision = await strategy.manage_position(
                A,
                sample,
                StateSnapshot({A: position}, {}),
                MarketContext(NOW.replace(hour=12, minute=minute)),
            )
            self.assertIsNone(decision.intent)
            position = dict(decision.patch.positions)[A]
            self.assertAlmostEqual(position.take_profit, target)

    async def test_entry_keeps_last_five_minute_indicators_when_refresh_times_out(self):
        gateway = Mock()
        now_ms = int(NOW.timestamp() * 1000)
        gateway.clock.now_ms.return_value = now_ms
        gateway.call = AsyncMock(side_effect=TimeoutError)
        data = BinanceMarketData(gateway, Mock())
        previous = now_ms - 300_000
        data.cache.oi_5m[BN] = [{"timestamp": previous, "sumOpenInterest": 200}]
        data.cache.lsr_5m[BN] = [{"timestamp": previous, "longShortRatio": 0.5}]
        data.cache.oi_history[BN, "1h"] = [
            {"timestamp": now_ms - i * 3_600_000, "sumOpenInterest": 100 + i % 2}
            for i in range(29, -1, -1)
        ]
        data.cache.lsr_1h[BN] = [
            {"timestamp": now_ms - i * 3_600_000, "longShortRatio": 1.5}
            for i in range(29, -1, -1)
        ]
        confirmation = await AUTOBN(data).check_side(BN, "LONG", NOW)
        self.assertTrue(confirmation.confirmed)
        self.assertEqual(confirmation.oi.time_ms, previous)
        self.assertEqual(confirmation.ratio, 0.5)
        self.assertEqual(gateway.call.await_count, 2)
        self.assertIsNone(await data.oi_5m(BN, require_current=True))
