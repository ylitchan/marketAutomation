import unittest
from unittest.mock import AsyncMock, Mock, patch

from trading.markets.base import InsufficientKlineHistory
from trading.markets.binance.data import BinanceMarketData


class BinanceKlineCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gateway = Mock()
        self.gateway.call = AsyncMock()
        self.data = BinanceMarketData(self.gateway, Mock())
        self.day = self.data.KLINE_INTERVAL_MS
        self.today = self.day * 100

    def bar(self, day):
        return (day, 10, 11, 9, 10, 100)

    def history(self, end, count):
        return [self.bar(end - i * self.day) for i in range(count, 0, -1)]

    async def test_short_history_skips_until_next_utc_day(self):
        tomorrow = self.today + self.day
        self.gateway.call.side_effect = [
            self.history(self.today, 28),
            self.history(tomorrow, 29),
        ]
        with patch.object(
            self.data, "_latest_bar", return_value=(self.today, self.bar(self.today))
        ) as latest:
            for _ in range(2):
                with self.assertRaisesRegex(InsufficientKlineHistory, "仅28根"):
                    await self.data.fetch_bars("TESTUSDT", None)
                self.gateway.call.assert_awaited_once()
            latest.return_value = (tomorrow, self.bar(tomorrow))
            for _ in range(2):
                self.assertEqual(len(await self.data.fetch_bars("TESTUSDT", None)), 30)
            self.assertEqual(self.gateway.call.await_count, 2)

    async def test_bad_history_is_retried(self):
        valid = self.history(self.today, 29)
        for bad in (
            [],
            valid[:-1],
            valid[:1] + valid[2:],
            self.history(self.today, 30),
            RuntimeError("offline"),
        ):
            with self.subTest(bad=type(bad).__name__):
                data = BinanceMarketData(self.gateway, Mock())
                self.gateway.call.reset_mock()
                self.gateway.call.side_effect = [bad, valid]
                with patch.object(
                    data, "_latest_bar", return_value=(self.today, self.bar(self.today))
                ):
                    self.assertFalse(await data.fetch_bars("TESTUSDT", None))
                    self.assertEqual(len(await data.fetch_bars("TESTUSDT", None)), 30)
                self.assertEqual(self.gateway.call.await_count, 2)
