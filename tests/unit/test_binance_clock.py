import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import requests

from trading.markets.binance.clock import BinanceClock

SERVER_MS = 1_800_000_000_000


class BinanceClockTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.time = self.enterContext(patch("trading.markets.binance.clock.time"))
        self.time.monotonic_ns.return_value = 0
        self.time.time.return_value = (SERVER_MS + 1600) / 1000
        self.fetch = AsyncMock(return_value={"serverTime": SERVER_MS})
        self.clock = BinanceClock(self.fetch)

    def advance(self, ms):
        self.time.monotonic_ns.return_value += ms * 1_000_000

    async def test_midpoint_and_wall_clock_jumps(self):
        async def fetch():
            self.advance(200)
            self.time.time.return_value = (SERVER_MS + 1700) / 1000
            return {"serverTime": SERVER_MS}

        self.assertEqual(self.clock.generation, 0)
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 1600)
        self.fetch.side_effect = fetch
        with self.assertLogs(level="INFO") as logs:
            self.assertTrue(await self.clock.sync())
        self.assertIn("offset_ms=-1600", logs.output[0])
        self.assertIn("rtt_ms=200", logs.output[0])
        self.assertEqual(self.clock.generation, 1)
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 100)
        for jump in (86400, -172800):
            self.time.time.return_value += jump
            self.advance(123)
        self.assertIs(type(self.clock.now_ms()), int)
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 346)

    async def test_regular_sync_refreshes_every_ten_minutes(self):
        self.assertTrue(await self.clock.sync())
        self.advance(599_999)
        for _ in range(3):
            self.assertTrue(await self.clock.sync())
        self.fetch.assert_awaited_once_with()
        self.advance(1)
        self.fetch.return_value = {"serverTime": SERVER_MS + 600_001}
        self.assertTrue(await self.clock.sync())
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 600_001)
        self.assertEqual(self.clock.generation, 2)
        self.assertEqual(self.fetch.await_count, 2)

    async def test_concurrent_rejections_share_refresh_but_next_generation_waits(self):
        self.assertTrue(await self.clock.sync())
        rejected = self.clock.generation
        started, release = asyncio.Event(), asyncio.Event()

        async def fetch():
            started.set()
            await release.wait()
            return {"serverTime": SERVER_MS + 50}

        self.fetch.side_effect = fetch
        calls = [
            asyncio.create_task(self.clock.sync(rejected=rejected)) for _ in range(4)
        ]
        await asyncio.wait_for(started.wait(), 1)
        try:
            self.assertEqual(await asyncio.to_thread(self.clock.now_ms), SERVER_MS)
        finally:
            release.set()
        self.assertEqual(await asyncio.gather(*calls), [True] * 4)
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 50)
        self.assertEqual(self.clock.generation, 2)
        for _ in range(3):
            self.assertFalse(await self.clock.sync(rejected=2))
        self.assertTrue(await self.clock.sync())
        self.assertEqual(self.fetch.await_count, 2)
        self.advance(5000)
        self.assertTrue(await self.clock.sync(rejected=2))
        self.assertEqual(self.clock.generation, 3)
        self.assertFalse(await self.clock.sync(rejected=1))
        self.assertFalse(await self.clock.sync(rejected=4))
        self.assertEqual(self.fetch.await_count, 3)

    async def test_failed_refresh_never_authorizes_retry_or_logs_exception_text(self):
        self.assertTrue(await self.clock.sync())

        async def fetch():
            await asyncio.sleep(0)
            raise RuntimeError("https://invalid.test/time?signature=fake-key")

        self.fetch.side_effect = fetch
        with self.assertLogs(level="WARNING") as logs:
            results = await asyncio.gather(
                *(self.clock.sync(rejected=1) for _ in range(4))
            )
        self.assertEqual(results, [False] * 4)
        self.assertNotRegex(
            "\n".join(logs.output), "https|invalid.test|signature|fake-key"
        )
        self.advance(1000)
        self.assertFalse(await self.clock.sync(rejected=1))
        self.assertEqual(self.clock.generation, 1)
        self.assertEqual(self.fetch.await_count, 2)
        self.advance(4000)
        self.fetch.side_effect = None
        self.assertTrue(await self.clock.sync(rejected=1))
        self.assertEqual(self.clock.generation, 2)

    async def test_failure_warning_reports_reason_and_rtt_without_private_data(self):
        private = "https://invalid.test/time?signature=fake-key"

        async def fetch():
            self.advance(delay_ms)
            if isinstance(response, Exception):
                raise response
            return response

        for response, delay_ms, reason in (
            (requests.ReadTimeout(private), 43, "timeout"),
            (RuntimeError(private), 27, "request_error"),
            ({"msg": private}, 15, "missing_server_time"),
            ({"serverTime": private}, 8, "invalid_server_time"),
            ({"serverTime": SERVER_MS}, 1001, "rtt_out_of_range"),
        ):
            with self.subTest(reason=reason):
                with self.assertLogs(level="WARNING") as logs:
                    self.assertFalse(await BinanceClock(fetch).sync())
                self.assertEqual(
                    logs.records[0].getMessage(),
                    "币安校时失败，未更新时钟样本 "
                    f"reason={reason} rtt_ms={delay_ms:.3f}",
                )
                self.assertNotIn(private, "\n".join(logs.output))

    async def test_invalid_samples_keep_local_time_without_authorizing_retry(self):
        invalid = (
            None,
            True,
            -1,
            0,
            "1800000000000",
            float(SERVER_MS),
            SERVER_MS // 1000,
            SERVER_MS * 1000,
        )
        for payload in (None, [], {}, *({"serverTime": value} for value in invalid)):
            with self.subTest(payload=payload), self.assertLogs(level="WARNING"):
                fetch = AsyncMock(return_value=payload)
                clock = BinanceClock(fetch)
                self.assertFalse(await clock.sync())
                self.assertFalse(await clock.sync(rejected=0))
                self.assertFalse(await clock.sync())
                fetch.assert_awaited_once_with()
                self.assertEqual(clock.generation, 0)
                self.assertEqual(clock.now_ms(), SERVER_MS + 1600)

    async def test_round_trip_limit_includes_exactly_one_second(self):
        async def fetch():
            self.advance(delay_ms)
            return {"serverTime": SERVER_MS}

        self.fetch.side_effect = fetch
        delay_ms = 1000
        self.assertTrue(await self.clock.sync())
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 500)
        delay_ms = 1001
        with self.assertLogs(level="WARNING"):
            self.assertFalse(await self.clock.sync(rejected=1))
        self.assertEqual(self.clock.generation, 1)
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 1501)

    async def test_failed_periodic_sync_keeps_good_sample_only_until_expiry(self):
        self.assertTrue(await self.clock.sync())
        self.fetch.side_effect = TimeoutError
        self.advance(600_000)
        with self.assertLogs(level="WARNING"):
            self.assertFalse(await self.clock.sync())
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 600_000)
        self.advance(1_200_000)
        self.time.time.return_value += 1800
        self.assertEqual(self.clock.now_ms(), SERVER_MS + 1_801_600)
        self.assertFalse(await self.clock.sync(rejected=0))
        self.assertEqual(self.clock.generation, 1)

    async def test_hung_fetch_times_out(self):
        self.fetch.side_effect = asyncio.Event().wait
        with self.assertLogs(level="WARNING") as logs:
            self.assertFalse(await asyncio.wait_for(self.clock.sync(), 2))
        self.assertIn("reason=timeout", logs.output[0])
        self.assertEqual(self.clock.generation, 0)
        self.assertFalse(await self.clock.sync(rejected=0))
        self.fetch.assert_awaited_once_with()

    async def test_cancellation_propagates_and_releases_refresh(self):
        started = asyncio.Event()

        async def fetch():
            started.set()
            await asyncio.Event().wait()

        self.fetch.side_effect = fetch
        task = asyncio.create_task(self.clock.sync())
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.clock.generation, 0)
        self.fetch.side_effect = None
        self.assertTrue(await self.clock.sync())
        self.assertEqual(self.clock.generation, 1)
