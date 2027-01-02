import asyncio
import datetime as dt
import logging
import time
from unittest.mock import AsyncMock, Mock, patch

import requests
from binance_common.errors import BadRequestError

from tests.fixtures.binance_time import (
    ACCOUNT,
    DAY,
    LEVERAGE,
    OFFLINE,
    POSITIONS,
    REJECT,
    TIME,
    BinanceTimeCase,
)
from tests.fixtures.history import BN, NOW, held
from trading.domain.order import ActionKind, TradeIntent
from trading.markets.binance.gateway import BinanceGateway


class BinanceTimeTests(BinanceTimeCase):
    async def test_slow_clock_all_positions_use_calibrated_signature(self):
        self.exchange.drift = -61000
        self.assertEqual(len(await self.gateway.positions()), 1)
        self.exchange.drift = 60000
        self.assertEqual(await self.gateway.position_amount(BN, "LONG"), (2, 100))
        self.assertEqual((await self.gateway.account())["equity"], 1000)
        self.exchange.positions = []
        self.assertTrue(await self.gateway.confirm_no_exposure(BN))
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 1)
        self.assertEqual(len(self.exchange.signed), 6)
        for _, params in self.exchange.signed:
            self.assertEqual(params.get("recvWindow"), ["60000"])
            self.assertLess(
                abs(int(params["timestamp"][0]) - self.exchange.server), 1000
            )

    async def test_account_clock_rejection_is_refreshed_only_once(self):
        self.exchange.drift = 0
        self.exchange.answers["GET", ACCOUNT] = [REJECT, REJECT]
        with self.assertRaises(BadRequestError) as error:
            await self.gateway.account()
        self.assertEqual(error.exception.status_code, -1021)
        self.assertEqual(self.exchange.calls.count(("GET", ACCOUNT)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_fast_clock_uses_first_exchange_tick_and_current_5m_cache(self):
        self.exchange.drift = 60000
        boundary = self.exchange.server // 300000 * 300000
        self.exchange.server = boundary + 290000
        await self.data.bootstrap(NOW)
        self.data._latest_klines.clear()
        self.data._active_generation = None
        await self.data._subscribe_active()
        bar = self.day_bar()
        for generation, delay in [(0, 250), (1, -1000), (1, 250)]:
            self.data._handle_ws_message(
                {"e": "kline", "s": BN, "E": self.exchange.server + delay, "k": bar},
                generation,
            )
            self.assertEqual(
                self.data._latest_bar(BN) is not None, generation == 1 and delay == 250
            )
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 200}]
        self.data.cache.lsr_5m[BN] = [{"timestamp": boundary, "longShortRatio": 1}]
        self.assertTrue(await self.data.oi_5m(BN, require_current=True))
        self.assertTrue(await self.data.lsr_5m(BN))
        self.assertEqual(self.exchange.calls, [("GET", TIME)])

    async def test_local_midnight_does_not_invalidate_exchange_day_or_hour(self):
        self.exchange.server = self.exchange.server // DAY * DAY + DAY - 10000
        self.exchange.drift = 60000
        local = dt.datetime.fromtimestamp(
            (self.exchange.server + self.exchange.drift) / 1000, dt.UTC
        )
        await self.data.bootstrap(local)
        self.tick()
        self.assertIsNotNone(self.data._latest_bar(BN))
        for period, interval in [("1h", 3600000), ("1d", DAY)]:
            boundary = self.exchange.server // interval * interval
            rows = [{"timestamp": boundary - i * interval} for i in range(29, -1, -1)]
            self.data.cache.oi_history[BN, period] = rows
            self.assertEqual(
                await self.data.oi_history(BN, local, period, require_current=True),
                rows,
            )
            if period == "1h":
                self.data.cache.lsr_1h[BN] = rows
                self.assertEqual(await self.data.lsr_1h(BN, local), rows)
        self.assertEqual(self.exchange.calls, [("GET", TIME)])

    async def test_time_error_during_leverage_rechecks_only_leverage(self):
        self.exchange.drift = 0
        self.exchange.positions = []
        self.exchange.answers["POST", LEVERAGE] = [REJECT]
        order = await self.engine.executor.prepare(
            TradeIntent(ActionKind.OPEN, BN, held(), 100, 10)
        )
        self.assertIsNotNone(order)
        self.assertEqual(self.exchange.calls.count(("POST", LEVERAGE)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 1)
        self.assertFalse(self.exchange.orders)

    async def test_calibration_is_shared_across_scans_and_concurrent_account_reads(
        self,
    ):
        for i in range(3):
            await self.data.bootstrap(NOW + dt.timedelta(minutes=i))
        results = await asyncio.gather(*(self.gateway.account() for _ in range(16)))
        self.assertEqual([r["equity"] for r in results], [1000] * 16)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 1)
        self.assertEqual(self.exchange.calls.count(("GET", ACCOUNT)), 16)

    async def test_sync_timeout_must_not_start_hidden_sdk_retries(self):
        self.gateway.market_client.rest_api.configuration.retries = 3
        self.gateway.market_client.rest_api.configuration.backoff = 1
        self.exchange.answers["GET", TIME] = [requests.Timeout("disconnected")]
        with self.assertLogs(level="WARNING") as logs:
            self.assertFalse(await self.gateway.clock.sync())
        self.assertEqual(self.exchange.calls, [("GET", TIME)])
        self.assertIn("reason=timeout", logs.output[0])
        self.assertNotIn("disconnected", str(logs.output))

    async def test_no_sensitive_error_in_failed_order_preparation_log(self):
        self.exchange.answers["GET", ACCOUNT] = [
            requests.Timeout("offline?signature=not-for-logs")
        ]
        self.exchange.positions = []
        self.engine.executor.logger = logging.getLogger("offline.time")
        with self.assertLogs(level="WARNING") as logs:
            order = await self.engine.executor.prepare(
                TradeIntent(ActionKind.OPEN, BN, held(), 100, 10)
            )
        self.assertIsNone(order)
        self.assertNotIn("not-for-logs", str(logs.output))

    async def test_reject_non_success_time_response(self):
        self.exchange.answers["GET", TIME] = [
            (302, {"serverTime": self.exchange.server})
        ]
        with self.assertLogs("AutoTrade.BinanceClock", level="WARNING") as logs:
            self.assertFalse(await self.gateway.clock.sync())
        self.assertIn("reason=invalid_response", logs.output[0])
        self.assertEqual(self.gateway.clock.generation, 0)

    async def test_invalid_clock_on_first_scan_can_recover_subscription_next_scan(self):
        self.exchange.drift = 60000
        self.exchange.answers["GET", TIME] = [(200, {})]
        await self.data.bootstrap(NOW)
        self.data._latest_klines.clear()
        self.data._active_generation = None
        await self.data._subscribe_active()
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns() + 6_000_000_000
            clock.time.return_value = (self.exchange.server + 60000) / 1000
            self.exchange.server += 6000
            await self.data.bootstrap(NOW + dt.timedelta(minutes=1))
            self.data._handle_ws_message(
                {
                    "e": "kline",
                    "s": BN,
                    "E": self.exchange.server + 250,
                    "k": self.day_bar(),
                },
                1,
            )
            self.assertIsNotNone(self.data._latest_bar(BN))
        self.assertEqual(self.exchange.calls, [("GET", TIME)] * 2)

    async def test_server_time_has_no_credentials_and_sessions_are_independent(self):
        other = BinanceGateway(api_key=OFFLINE, api_secret=OFFLINE)
        for client in (other.market_client, other.papi_client):
            session = client.rest_api._session
            self.addCleanup(session.close)
            session.trust_env = False
            session.mount("https://", self.exchange)
            session.mount("http://", self.exchange)
        other.diagnostics.report = Mock()
        self.assertTrue(await self.gateway.clock.sync())
        first = self.gateway.clock.now_ms()
        self.exchange.server -= 120000
        self.assertEqual(len(await other.positions()), 1)
        self.assertGreater(self.gateway.clock.now_ms() - other.clock.now_ms(), 119000)
        self.assertLess(abs(self.gateway.clock.now_ms() - first), 1000)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_concurrent_explicit_time_errors_share_one_refresh(self):
        self.exchange.drift = 0
        self.assertTrue(await self.gateway.clock.sync())
        ready = asyncio.Event()
        count = 0
        original = self.gateway.call

        async def call(method, *a, **kw):
            nonlocal count
            if (
                method == self.gateway.papi_client.rest_api.account_information
                and count < 5
            ):
                count += 1
                if count == 5:
                    ready.set()
                await ready.wait()
                raise BadRequestError("clock", -1021)
            return await original(method, *a, **kw)

        with patch.object(self.gateway, "call", side_effect=call):
            results = await asyncio.wait_for(
                asyncio.gather(*(self.gateway.account() for _ in range(5))), 3
            )
        self.assertEqual([r["equity"] for r in results], [1000] * 5)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", ACCOUNT)), 5)

    async def test_recovered_candidate_uses_its_own_subscription_time(self):
        self.exchange.drift = 0
        self.assertTrue(await self.gateway.clock.sync())
        self.data._stream.disconnected = asyncio.Event()
        self.data._ws_task = asyncio.current_task()
        self.data._latest_klines.clear()
        self.data._active_generation = None
        await self.data._subscribe_active()
        stamp = self.gateway.clock.now_ms()
        self.data._handle_ws_message(
            {"e": "kline", "s": BN, "E": stamp + 100, "k": self.day_bar()}, 1
        )
        added = "NEWUSDT"
        with patch("trading.markets.binance.data.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns() + 2_000_000_000
            await self.data.extend_slot((added,))
        self.assertIsNotNone(self.data._latest_bar(BN))
        tick = {"e": "kline", "s": added, "k": self.day_bar() | {"s": added}}
        self.data._handle_ws_message(tick | {"E": stamp + 500}, 1)
        self.assertIsNone(self.data._latest_bar(added))
        self.data._handle_ws_message(tick | {"E": stamp + 3000}, 1)
        self.assertIsNotNone(self.data._latest_bar(added))

    async def test_recalibration_invalidates_event_accepted_before_subscription(self):
        self.exchange.drift = -61000
        self.exchange.answers["GET", TIME] = [(200, {})]
        self.assertFalse(await self.gateway.clock.sync())
        self.data._latest_klines.clear()
        self.data._active_generation = None
        await self.data._subscribe_active()
        bar = self.day_bar()
        self.data._handle_ws_message(
            {"e": "kline", "s": BN, "E": self.exchange.server - 30000, "k": bar}, 1
        )
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns() + 6_000_000_000
            clock.time.return_value = (self.exchange.server - 55000) / 1000
            self.exchange.server += 6000
            self.assertTrue(await self.gateway.clock.sync())
            self.assertIsNone(self.data._latest_bar(BN))
            self.data._handle_ws_message(
                {"e": "kline", "s": BN, "E": self.exchange.server, "k": bar}, 1
            )
            self.assertIsNotNone(self.data._latest_bar(BN))

    async def test_recalibration_corrects_hour_of_same_scan(self):
        original = self.exchange.server // 3600000 * 3600000
        self.exchange.server = original + 500
        await self.data.bootstrap(NOW)
        self.exchange.server = original - 1500
        self.exchange.answers["GET", POSITIONS] = [REJECT]
        self.assertTrue(await self.gateway.positions())
        old = original - 3600000
        rows = [{"timestamp": old - i * 3600000} for i in range(29, -1, -1)]
        self.data.cache.oi_history[BN, "1h"] = rows
        self.assertEqual(
            await self.data.oi_history(BN, NOW, "1h", require_current=True), rows
        )
        prior = NOW - dt.timedelta(hours=3)
        self.assertEqual(
            self.data._utc_history_boundary_ms(prior, "1h"),
            int(prior.timestamp() * 1000),
        )

    async def test_bad_time_recheck_does_not_leak_error_text(self):
        self.exchange.answers["GET", POSITIONS] = [
            REJECT,
            (400, {"code": "signature=fake", "msg": "clock"}),
        ]
        with self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(await self.gateway.position_amount(BN))
        messages = str(logs.output)
        self.assertIn("-1021", messages)
        self.assertIn("query_um_position_information", messages)
        self.assertNotIn("signature=", messages)

    async def test_ordinary_signed_requests_no_time_error_do_not_create_refresh_storm(
        self,
    ):
        self.exchange.drift = 0
        self.exchange.answers["GET", POSITIONS] = [
            (400, {"code": -1022, "msg": "-1021"})
        ] * 3
        for _ in range(3):
            self.assertIsNone(await self.gateway.position_amount(BN))
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 1)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 3)

    async def test_exchange_hour_and_day_roll_over_during_scan(self):
        midnight = self.exchange.server // DAY * DAY + DAY
        self.exchange.server = midnight - 1600
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.return_value = midnight / 1000
            await self.data.bootstrap(NOW)
            clock.monotonic_ns.return_value += 4_600_000_000

            def history(step):
                return [
                    {"timestamp": midnight - i * step, "sumOpenInterest": 200}
                    for i in range(30, -1, -1)
                ]

            for period, step in [("1h", 3600000), ("1d", DAY)]:
                rows = history(step)
                self.data.cache.oi_history[BN, period] = rows[:-1]
                self.gateway.call = AsyncMock(return_value=rows[1:])
                current = await self.data.oi_history(
                    BN, NOW, period, require_current=True
                )
                self.assertEqual(current[-1]["timestamp"], midnight)
                self.gateway.call.assert_awaited_once()
            rows = history(3600000)
            self.data.cache.lsr_1h[BN] = rows[:-1]
            self.gateway.call = AsyncMock(return_value=rows[1:])
            self.assertEqual(
                (await self.data.lsr_1h(BN, NOW))[-1]["timestamp"], midnight
            )
            self.gateway.call.assert_awaited_once()

    async def test_oi_history_cannot_return_old_hour_as_current_after_slow_read(self):
        boundary = self.exchange.server // 3600000 * 3600000 + 3600000
        self.exchange.server = boundary - 1600
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.return_value = boundary / 1000
            await self.data.bootstrap(NOW)

            async def cross(*a, **kw):
                clock.monotonic_ns.return_value += 2_000_000_000
                return [{"timestamp": boundary - i * 3600000} for i in range(30, 0, -1)]

            self.gateway.call = AsyncMock(side_effect=cross)
            self.assertIsNone(
                await self.data.oi_history(BN, NOW, "1h", require_current=True)
            )
