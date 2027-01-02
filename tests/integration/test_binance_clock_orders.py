import asyncio
import time
from unittest.mock import AsyncMock, patch

import requests

from tests.fixtures.binance_time import (
    ACCOUNT,
    DAY,
    LEVERAGE,
    MARK,
    ORDER,
    POSITIONS,
    REJECT,
    TIME,
    BinanceTimeCase,
)
from tests.fixtures.history import BN, NOW, held
from trading.domain.order import ActionKind, OrderSignal, TradeIntent
from trading.domain.position import PendingHolding
from trading.domain.state import StatePatch
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext


class ClockOrderTests(BinanceTimeCase):
    async def test_fast_clock_must_not_skip_price_stop_at_position_query(self):
        self.assertEqual(await self.stop(), ScanOutcome.PROCESSED)
        self.assert_closed(1)
        self.assertEqual(
            self.exchange.calls,
            [("GET", TIME), ("GET", POSITIONS), ("POST", ORDER), ("GET", POSITIONS)],
        )

    async def test_direct_time_rejection_rechecks_holding_and_reuses_order(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assert_closed(2)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 3)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)
        self.assertNotIn(("GET", ORDER), self.exchange.calls)

    async def test_second_rejection_stops(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [REJECT, REJECT]
        await self.stop()
        self.assert_rejected(2)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_recalibration_failure_does_not_make_rejected_submit_unknown(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [REJECT]
        self.exchange.answers["GET", TIME] = [None, requests.Timeout("offline")]
        await self.stop()
        self.assert_rejected(1)
        self.assertNotIn(("GET", ORDER), self.exchange.calls)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_recheck_skips_changed_quantity(self):
        self.exchange.drift = 0

        def shrink():
            self.exchange.positions[0]["positionAmt"] = "1"
            return REJECT

        self.exchange.answers["POST", ORDER] = [shrink]
        await self.stop()
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 2)

    async def test_recheck_skips_price_recovery(self):
        self.exchange.drift = 0

        def rebound():
            self.tick(103)
            return REJECT

        self.exchange.answers["POST", ORDER] = [rebound]
        await self.stop()
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_only_integer_timestamp_error_triggers_calibration(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [(400, {"code": -1022, "msg": "-1021"})]
        await self.stop()
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 1)

    async def test_new_tick_below_same_stop_can_still_exit(self):
        def still_below():
            self.exchange.server += 25
            self.tick(84)
            return REJECT

        self.exchange.answers["POST", ORDER] = [still_below]
        await self.stop()
        self.assert_closed(2)
        self.assertEqual(self.rows("trades")[0]["signal_price"], 85)

    async def test_changed_while_rechecking_holding_blocks_retry(self):
        def rebound():
            self.tick(104)

        self.exchange.answers["POST", ORDER] = [REJECT]
        self.exchange.answers["GET", POSITIONS] = [None, rebound]
        await self.stop()
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 2)

    async def test_expired_slot_cannot_send_again(self):
        def expire():
            self.data._slot_deadline = time.monotonic() - 1
            return REJECT

        self.exchange.answers["POST", ORDER] = [expire]
        await self.stop()
        self.assert_rejected(1)

    async def test_flat_after_rejection_is_not_a_fill(self):
        def flat():
            self.exchange.positions = []
            return REJECT

        self.exchange.answers["POST", ORDER] = [flat]
        await self.stop()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertFalse(self.state.pending_symbols() or self.rows("trades"))
        self.notifications.send.assert_not_awaited()

    async def test_clock_rejection_rechecks_position_before_first_submit(self):
        self.exchange.answers["GET", POSITIONS] = [REJECT]
        await self.stop()
        self.assert_closed(1)
        self.assertEqual(
            self.exchange.calls[:4],
            [("GET", TIME), ("GET", POSITIONS), ("GET", TIME), ("GET", POSITIONS)],
        )

    async def test_rejected_recheck_after_failed_initial_sample_does_not_blindly_resubmit(
        self,
    ):
        self.exchange.answers["GET", TIME] = [(200, {"serverTime": 0})]
        await self.stop()
        self.assert_rejected(0)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 1)

    async def test_stale_signal_after_time_refresh_does_not_submit(self):
        def expire():
            self.exchange.server += 60000
            return REJECT

        self.exchange.answers["POST", ORDER] = [expire]
        await self.stop()
        self.assert_rejected(1)

    async def test_malformed_business_code_does_not_replay_submit(self):
        self.exchange.answers["POST", ORDER] = [
            (400, {"code": "-1021", "msg": "-1021"})
        ]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 1)
        self.assertEqual(self.exchange.calls.count(("GET", ORDER)), 1)

    async def open_or_add(self, kind):
        opening = kind == ActionKind.OPEN
        price = 101 if opening else 96
        self.tick(price)
        position = held(
            entry_price=101 if opening else 110, stop_loss=90, take_profit=125
        )
        if opening:
            self.exchange.positions = []
            self.state.apply(StatePatch(positions=((BN, None),)))
        else:
            self.seed(position)
            self.exchange.positions[0]["entryPrice"] = "110"
        self.state.save()
        intent = TradeIntent(
            kind,
            BN,
            position,
            price,
            10,
            observation=self.long_observation() if opening else None,
        )
        signal = OrderSignal(
            signal_time=NOW,
            quote_ms=self.exchange.server,
            high=105,
            low=84,
            volume=5,
            atr=10,
            strategy_version=None,
        )
        result = await self.engine.execute_action(
            intent, MarketContext(NOW), signal=signal
        )
        await self.flush()
        return result

    async def test_same_open_retry_sends_one_signal_and_one_trade(self):
        self.exchange.answers["POST", ORDER] = [REJECT]
        self.assertTrue(await self.open_or_add(ActionKind.OPEN))
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertEqual(
            len({p["newClientOrderId"][0] for p in self.exchange.orders}), 1
        )
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", ACCOUNT)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", MARK)), 2)
        self.assertEqual(
            [x.kwargs["channel"] for x in self.notifications.send.await_args_list],
            ["feishu", "pushplus"],
        )
        self.assertEqual([r["action"] for r in self.rows("trades")], ["OPEN"])
        self.assertFalse(self.state.pending_symbols())

    async def test_no_retry_if_mark_touches_stop(self):
        def stop():
            self.exchange.mark = 90
            return REJECT

        self.exchange.answers["POST", ORDER] = [stop]
        self.assertFalse(await self.open_or_add(ActionKind.OPEN))
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertEqual(self.exchange.calls.count(("POST", LEVERAGE)), 1)
        self.assertFalse(self.state.pending_symbols() or self.rows("trades"))
        self.notifications.send.assert_awaited_once()

    async def test_no_retry_when_add_size_changed_even_if_order_quantity_equal(self):
        def changed():
            self.exchange.positions[0]["positionAmt"] = "3"
            return REJECT

        self.exchange.answers["POST", ORDER] = [changed]
        self.assertFalse(await self.open_or_add(ActionKind.ADD))
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("POST", LEVERAGE)), 1)

    async def test_no_retry_when_add_cost_changed_even_if_still_crossed(self):
        def changed():
            self.exchange.positions[0]["entryPrice"] = "111"
            return REJECT

        self.exchange.answers["POST", ORDER] = [changed]
        self.assertFalse(await self.open_or_add(ActionKind.ADD))
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("POST", LEVERAGE)), 1)

    async def test_disappearing_exposure_is_not_a_successful_add(self):
        def cleared():
            self.exchange.positions = []
            return REJECT

        self.exchange.answers["POST", ORDER] = [cleared]
        self.assertFalse(await self.open_or_add(ActionKind.ADD))
        self.assertFalse(
            self.state.pending_symbols()
            or self.rows("trades")
            or self.state.snapshot().positions
        )
        self.assertEqual(len(self.exchange.orders), 1)

    async def test_failure_during_revalidation_resolves_definite_rejection(self):
        self.exchange.answers["POST", ORDER] = [REJECT]
        with patch.object(
            self.engine.executor, "prepare_retry", side_effect=RuntimeError("offline")
        ):
            self.assertEqual(await self.stop(), ScanOutcome.PROCESSED)
        self.assert_rejected(1)

    async def test_recheck_cannot_reuse_quote_after_subscription_reset(self):
        def reset():
            self.data._connection_failed(TimeoutError("offline"))
            return REJECT

        self.exchange.answers["POST", ORDER] = [reset]
        await self.stop()
        self.assert_rejected(1)

    async def test_successful_recheck_and_reversal_only_after_full_exit(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assertEqual(
            [p["positionSide"][0] for p in self.exchange.orders],
            ["LONG", "LONG", "SHORT"],
        )
        ids = [p["newClientOrderId"][0] for p in self.exchange.orders]
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[1], ids[2])
        self.assertEqual(
            [row["action"] for row in self.rows("trades")], ["CLOSE", "OPEN"]
        )
        self.assertEqual(
            self.state.snapshot().positions[BN].position_side.value, "SHORT"
        )

    async def test_partial_fill_on_retry_does_not_reverse(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        def partial():
            return 200, self.exchange.fill() | {"status": "EXPIRED", "executedQty": "1"}

        self.exchange.answers["POST", ORDER] = [REJECT, partial]
        await self.stop()
        self.assert_closed(2)

    async def test_real_wire_rejection_corrects_timestamp_and_signature(self):
        def move_clock():
            self.exchange.server -= 1600

        self.exchange.answers["POST", ORDER] = [move_clock]
        self.data._latest_klines[BN] = (
            self.exchange.server - 3000,
            self.data._latest_klines[BN][1],
        )
        await self.stop()
        self.assert_closed(2)
        first, second = [int(item["timestamp"][0]) for item in self.exchange.orders]
        self.assertGreaterEqual(first - self.exchange.server, 1000)
        self.assertLess(abs(second - self.exchange.server), 1000)
        self.assertNotEqual(first, second)

    async def test_signed_request_waiting_for_new_sample_cannot_retry_with_that_same_sample(
        self,
    ):
        await self.gateway.clock.sync()
        original = self.gateway.call

        async def change_while_queued(method, *args, **kwargs):
            if method == self.gateway.papi_client.rest_api.new_um_order:
                self.assertTrue(
                    await self.gateway.clock.sync(
                        rejected=self.gateway.clock.generation
                    )
                )
            return await original(method, *args, **kwargs)

        self.exchange.answers["POST", ORDER] = [REJECT]
        with patch.object(self.gateway, "call", side_effect=change_while_queued):
            await self.stop()
        self.assert_rejected(1)

    async def test_recalibration_cannot_make_prior_oi_bar_a_current_exit_trigger(self):
        self.tick(100)
        await self.data.bootstrap(NOW)
        boundary = self.exchange.server // 300000 * 300000
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 50}]
        self.exchange.answers["POST", ORDER] = [REJECT]

        def during_recheck():
            self.data.cache.oi_5m[BN] = [
                {"timestamp": boundary, "sumOpenInterest": 150}
            ]

        self.exchange.answers["GET", POSITIONS] = [None, during_recheck]
        await self.stop()
        self.assert_rejected(1)

    async def test_unchanged_oi_and_new_volume_can_still_exit(self):
        self.tick(100)
        await self.data.bootstrap(NOW)
        boundary = self.exchange.server // 300000 * 300000
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 50}]

        def volume():
            stamp, bar = self.data._latest_klines[BN]
            self.data._latest_klines[BN] = stamp + 50, (*bar[:-1], 6)
            return REJECT

        self.exchange.answers["POST", ORDER] = [volume]
        await self.stop()
        self.assert_closed(2)

    async def test_rejected_take_profit_rechecks_and_never_doubles_count(self):
        self.data._latest_klines[BN] = (
            self.exchange.server,
            (self.exchange.server // DAY * DAY, 100, 115, 95, 111, 5),
        )

        def higher():
            self.data._latest_klines[BN] = (
                self.exchange.server + 10,
                (self.exchange.server // DAY * DAY, 100, 115, 95, 112, 10),
            )
            return REJECT

        def partial():
            body = self.exchange.fill()
            self.exchange.positions = [
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "positionAmt": "0.6",
                    "entryPrice": "100",
                }
            ]
            return 200, body

        self.exchange.answers["POST", ORDER] = [higher, partial]
        await self.stop()
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertEqual(self.state.snapshot().positions[BN].tp_count, 1)
        self.assertEqual(len(self.rows("trades")), 1)
        self.notifications.send.assert_awaited_once()

    async def test_marked_long_retries_only_with_same_signal_inputs(self):
        self.tick(96)
        self.seed(held(entry_price=110, stop_loss=90))
        self.exchange.positions[0]["entryPrice"] = "110"
        self.state.save()
        self.data.cache.oi_5m[BN] = [
            {
                "timestamp": self.exchange.server // 300000 * 300000,
                "sumOpenInterest": 200,
            }
        ]

        def filled():
            body = self.exchange.fill()
            self.exchange.positions = [
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "positionAmt": "3",
                    "entryPrice": "106.5",
                }
            ]
            return 200, body

        self.exchange.answers["POST", ORDER] = [REJECT, filled]
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 1)
        self.assertEqual([x["action"] for x in self.rows("trades")], ["ADD"])
        self.assertEqual(
            self.exchange.orders[0]["newClientOrderId"],
            self.exchange.orders[1]["newClientOrderId"],
        )

    async def test_stale_reversal_input_does_not_block_independent_price_stop(self):
        self.reverse_observation(150, stale=True)
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assert_closed(2)

    async def test_never_retry_when_reversal_changes_or_expires(self):
        self.reverse_observation(80, stale=True)
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assert_rejected(1)

    async def test_retry_never_changes_small_profit_close_ratio(self):
        self.exchange.positions[0]["positionAmt"] = "0.13"
        self.data._latest_klines[BN] = (
            self.exchange.server,
            (self.exchange.server // DAY * DAY, 100, 115, 95, 109, 5),
        )

        def moved_above_minimum():
            self.data._latest_klines[BN] = (
                self.exchange.server + 10,
                (self.exchange.server // DAY * DAY, 100, 115, 95, 111, 10),
            )
            return REJECT

        self.exchange.answers["POST", ORDER] = [moved_above_minimum]
        await self.stop()
        self.assertEqual(self.exchange.orders[0]["quantity"], ["0.13"])
        self.assert_rejected(1)

    async def test_reversal_after_retried_close_checks_latest_signal(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        def changed():
            self.tick(101)

        self.exchange.answers["POST", ORDER] = [REJECT]
        self.exchange.answers["GET", POSITIONS] = [None, None, changed]
        await self.stop()
        self.assert_closed(2)
        self.assertNotIn(("GET", ACCOUNT), self.exchange.calls)

    async def test_no_reversal_if_changed_during_open_preparation_after_retried_close(
        self,
    ):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        def changed():
            self.tick(101)

        self.exchange.answers["POST", ORDER] = [REJECT]
        self.exchange.answers["GET", MARK] = [changed]
        await self.stop()
        self.assert_closed(2)

    async def test_recovered_oi_stop_must_not_be_reclassified_as_price_stop(self):
        self.state.apply(StatePatch(positions=((BN, None),)))
        self.data.require_position_recovery(BN)
        self.data.oi_5m = AsyncMock(
            return_value=[
                {
                    "timestamp": self.exchange.server // 300000 * 300000 - 300000,
                    "sumOpenInterest": 50,
                }
            ]
        )
        self.data.oi_history = AsyncMock(return_value=[{"sumOpenInterest": 100}] * 30)
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assertEqual(self.rows("market")[0]["strategy"], "N")
        self.assert_rejected(1)

    async def test_retry_recalculates_ratio_even_if_price_changes_during_recheck(self):
        self.exchange.positions[0]["positionAmt"] = "0.13"
        self.data._latest_klines[BN] = (
            self.exchange.server,
            (self.exchange.server // DAY * DAY, 100, 115, 95, 111, 5),
        )

        def move():
            self.data._latest_klines[BN] = (
                self.exchange.server + 10,
                (self.exchange.server // DAY * DAY, 100, 115, 95, 109, 10),
            )

        self.exchange.answers["GET", POSITIONS] = [None, move]
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assertEqual(self.exchange.orders[0]["quantity"], ["0.091"])
        self.assert_rejected(1)

    async def test_reversal_rechecked_after_signal_notification(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        async def changed(message, *, channel):
            if channel == "feishu":
                self.tick(101)

        self.notifications.send.side_effect = changed
        self.exchange.answers["POST", ORDER] = [REJECT]
        await self.stop()
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertFalse(
            self.state.pending_symbols() or self.state.snapshot().positions
        )
        self.assertEqual(len(self.rows("trades")), 1)

    async def test_reversal_rechecks_after_postfill_position_time_recovery(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        def changed():
            self.tick(101)

        self.exchange.answers["GET", POSITIONS] = [None, REJECT, changed]
        await self.stop()
        self.assert_closed(1)
        self.assertNotIn(("GET", ACCOUNT), self.exchange.calls)

    async def test_reversal_after_postfill_position_recovery_allows_valid_signal(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)
        self.exchange.answers["GET", POSITIONS] = [None, REJECT, None]
        await self.stop()
        self.assertEqual(
            [p["positionSide"][0] for p in self.exchange.orders], ["LONG", "SHORT"]
        )
        self.assertEqual([r["action"] for r in self.rows("trades")], ["CLOSE", "OPEN"])
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_reversal_no_open_after_late_balance_time_correction(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        def changed():
            self.tick(101)

        self.exchange.answers["GET", ACCOUNT] = [REJECT, changed]
        await self.stop()
        self.assert_closed(1)

    async def test_clock_recovery_during_position_read_rechecks_stop_signal(self):
        def changed():
            self.tick(103)

        self.exchange.answers["GET", POSITIONS] = [REJECT, changed]
        await self.stop()
        self.assert_rejected(0)

    async def test_open_when_account_clock_recovered_must_not_use_stale_signal(self):
        def changed():
            self.tick(99)

        self.exchange.answers["GET", ACCOUNT] = [REJECT, changed]
        self.assertFalse(await self.open_or_add(ActionKind.OPEN))
        self.assertFalse(
            self.exchange.orders or self.state.pending_symbols() or self.rows("trades")
        )
        self.notifications.send.assert_not_awaited()

    async def test_oi_stop_keeps_valid_exit_after_price_moves(self):
        self.tick(100)
        await self.data.bootstrap(NOW)
        boundary = self.exchange.server // 300000 * 300000
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 50}]

        def moved():
            self.tick(99)
            return REJECT

        self.exchange.answers["POST", ORDER] = [moved]
        await self.stop()
        self.assert_closed(2)
        self.assertEqual(self.rows("trades")[0]["signal_price"], 100)

    async def test_oi_stop_cannot_use_quote_already_in_new_five_minute_period(self):
        boundary = self.exchange.server // 300000 * 300000
        self.exchange.server = boundary + 299200
        self.tick(100)
        await self.data.bootstrap(NOW)
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 50}]

        def moved():
            self.exchange.server = boundary + 299700
            _, bar = self.data._latest_klines[BN]
            self.data._latest_klines[BN] = boundary + 300050, bar
            return REJECT

        self.exchange.answers["POST", ORDER] = [moved]
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.return_value = self.exchange.server / 1000
            await self.stop()
        self.assert_rejected(1)

    async def test_checked_first_submission_retains_one_time_rejection_retry(self):
        self.exchange.answers["GET", POSITIONS] = [REJECT]
        self.exchange.answers["POST", ORDER] = [REJECT, REJECT]
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.return_value = self.exchange.server / 1000
            original = self.gateway.position_amount

            async def slow_recheck(*args):
                response = await original(*args)
                self.exchange.server += 6000
                clock.monotonic_ns.return_value += 6_000_000_000
                return response

            self.gateway.position_amount = slow_recheck
            await self.stop()
        self.assert_rejected(2)
        self.assertEqual(
            len({p["newClientOrderId"][0] for p in self.exchange.orders}), 1
        )
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 3)

    async def test_no_stale_reversal_after_queried_fill_and_corrected_time(self):
        self.tick(99)
        self.reverse_observation(80, stale=False)

        def lost():
            self.exchange.fill()
            return requests.Timeout("lost")

        def changed():
            self.tick(101)

        self.exchange.answers["POST", ORDER] = [lost]
        self.exchange.answers["GET", ORDER] = [REJECT, changed]
        await self.stop()
        self.assert_closed(1)
        self.assertNotIn(("GET", ACCOUNT), self.exchange.calls)

    async def _recover_account_while_queued(self, price):
        original = self.gateway.call
        self.exchange.answers["GET", ACCOUNT] = [REJECT]
        queued = False

        async def dispatch(method, *args, **kwargs):
            nonlocal queued
            if not queued and self.state.pending_order(BN) is not None:
                queued = True
                await self.gateway.account()
                self.tick(price)
            return await original(method, *args, **kwargs)

        with patch.object(self.gateway, "call", side_effect=dispatch):
            self.assertEqual(await self.stop(), ScanOutcome.PROCESSED)
        self.assertEqual(self.exchange.calls.count(("GET", ACCOUNT)), 2)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_concurrent_recovery_while_first_order_queued_invalidates_stop(self):
        await self._recover_account_while_queued(103)
        self.assert_rejected(0)
        self.assertNotIn(("GET", ORDER), self.exchange.calls)

    async def test_concurrent_recovery_while_first_order_queued_keeps_valid_stop(self):
        await self._recover_account_while_queued(84)
        self.assert_closed(1)

    async def test_final_rejection_after_cooldown_does_not_refresh_again(self):
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.return_value = self.exchange.server / 1000

            def reject_late():
                self.exchange.server += 6000
                clock.monotonic_ns.return_value += 6_000_000_000
                return REJECT

            self.exchange.answers["POST", ORDER] = [REJECT, reject_late]
            await self.stop()
        self.assert_rejected(2)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)
        self.assertNotIn(("GET", ORDER), self.exchange.calls)

    async def _recover_during_preparation(self, age_ms):
        self.exchange.drift = -61_000
        self.exchange.answers["GET", TIME] = [(200, {})]
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.side_effect = lambda: (
                (self.exchange.server + self.exchange.drift) / 1000
            )
            await self.data.bootstrap(NOW)
            self.data._latest_klines.clear()
            self.data._active_generation = None
            await self.data._subscribe_active()
            self.exchange.server += 6000
            clock.monotonic_ns.return_value += 6_000_000_000
            self.data._handle_ws_message(
                {
                    "e": "kline",
                    "s": BN,
                    "E": self.exchange.server - age_ms,
                    "k": self.day_bar(),
                },
                1,
            )
            self.assertIsNotNone(self.data._latest_bar(BN))
            self.assertEqual(await self.stop(), ScanOutcome.PROCESSED)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_recover_local_fallback_discards_pre_subscription_stop(self):
        await self._recover_during_preparation(30_000)
        self.assert_rejected(0)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 1)

    async def test_recover_local_fallback_keeps_post_subscription_stop(self):
        await self._recover_during_preparation(1000)
        self.assert_closed(1)

    async def _add_after_oi_time_correction(self, value, *, stale=False, reject=False):
        self.exchange.positions[0]["entryPrice"] = "110"
        self.seed(held(entry_price=110, stop_loss=90))
        self.state.save()
        self.tick(96)
        self.exchange.drift = -20_000 if reject else -61_000
        self.exchange.answers["GET", TIME] = [(200, {})]
        boundary = self.exchange.server // 300000 * 300000
        oi = {
            "timestamp": boundary - (600000 if stale else 0),
            "sumOpenInterest": value,
        }
        self.exchange.answers["GET", "/futures/data/openInterestHist"] = [(200, [oi])]
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.side_effect = lambda: (
                (self.exchange.server + self.exchange.drift) / 1000
            )
            await self.data.bootstrap(NOW)

            def advance():
                self.exchange.server += 6000
                clock.monotonic_ns.return_value += 6_000_000_000

            def delayed_rejection():
                advance()
                return REJECT

            if reject:
                self.exchange.answers["POST", ORDER] = [delayed_rejection]
            else:
                advance()
            self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
            await self.flush()
        [check] = self.rows("market")
        self.assertEqual((check["intent"], check["oi_5m"]), ("ADD", "unavailable"))
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)
        self.assertEqual(
            self.exchange.calls.count(("GET", "/futures/data/openInterestHist")), 1
        )

    async def test_correction_restores_oi_stop_and_blocks_stale_add(self):
        await self._add_after_oi_time_correction(50)
        self.assert_rejected(0)
        self.assertEqual(self.state.snapshot().positions[BN].dca_count, 0)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        self.assert_closed(1)
        self.assertEqual(self.rows("trades")[0]["close_reason"], "OI止损")

    async def test_correction_at_oi_stop_threshold_blocks_stale_add(self):
        await self._add_after_oi_time_correction(100)
        self.assert_rejected(0)

    async def test_correction_above_oi_stop_keeps_valid_add(self):
        await self._add_after_oi_time_correction(101)
        self.assertEqual([row["action"] for row in self.rows("trades")], ["ADD"])
        self.assertEqual(len(self.exchange.orders), 1)

    async def test_correction_still_stale_oi_keeps_original_add_rule(self):
        await self._add_after_oi_time_correction(50, stale=True)
        self.assertEqual([row["action"] for row in self.rows("trades")], ["ADD"])
        self.assertEqual(len(self.exchange.orders), 1)

    async def test_correction_after_submission_rejects_add_retry_at_oi_stop(self):
        await self._add_after_oi_time_correction(50, reject=True)
        self.assert_rejected(1)
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 1)
        self.assertEqual(self.exchange.calls.count(("GET", ACCOUNT)), 1)
        self.assertEqual(self.exchange.calls.count(("POST", LEVERAGE)), 1)

    async def test_correction_invalid_oi_keeps_original_add_rule(self):
        await self._add_after_oi_time_correction(0)
        self.assertEqual([row["action"] for row in self.rows("trades")], ["ADD"])
        self.assertEqual(len(self.exchange.orders), 1)

    async def _recover_profitable_long(self, *, changed=False, next_price=None):
        self.tick(100)
        self.state.apply(StatePatch(positions=((BN, None),)))
        self.exchange.positions[0]["entryPrice"] = "90"
        self.data.require_position_recovery(BN)
        await self.data.bootstrap(NOW)
        boundary = self.exchange.server // 300000 * 300000
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 50}]
        self.data.cache.oi_history[BN, "1h"] = [
            {"timestamp": boundary - i * 3600000, "sumOpenInterest": 100}
            for i in range(29, -1, -1)
        ]

        def reject():
            if next_price is not None:
                self.tick(next_price)
            if changed:
                self.data.cache.oi_5m[BN] = [
                    {"timestamp": boundary, "sumOpenInterest": 150}
                ]
            return REJECT

        self.exchange.answers["POST", ORDER] = [reject]
        await self.stop()
        [check] = self.rows("market")
        self.assertEqual(check["strategy"], "N")
        self.assertEqual(check["recovered_oi_threshold"], 100)
        self.assertEqual(check["oi_5m"]["value"], 50)
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_recovered_oi_stop_is_not_ordinary_first_profit(self):
        await self._recover_profitable_long()
        self.assert_closed(2)
        [trade] = self.rows("trades")
        self.assertEqual(trade["close_reason"], "OI止损")
        self.assertEqual(trade["tp_count"], 0)

    async def test_recovered_profitable_long_rejects_changed_oi(self):
        await self._recover_profitable_long(changed=True)
        self.assert_rejected(1)

    async def test_recovered_oi_stop_still_valid_after_tick_in_profit_zone(self):
        await self._recover_profitable_long(next_price=99)
        self.assert_closed(2)
        self.assertIsNone(self.rows("trades")[0]["take_profit_stage"])

    async def test_ordinary_oi_stop_cannot_override_new_partial_profit(self):
        self.tick(100)
        self.seed(held(entry_price=99, stop_loss=90, take_profit=111))
        self.exchange.positions[0]["entryPrice"] = "99"
        await self.data.bootstrap(NOW)
        boundary = self.exchange.server // 300000 * 300000
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 50}]

        def move():
            self.tick(104)
            return REJECT

        self.exchange.answers["POST", ORDER] = [move]
        await self.stop()
        self.assertEqual(self.rows("market")[0]["oi_5m"]["value"], 50)
        self.assert_rejected(1)


class LateRuleTests(BinanceTimeCase):
    def setUp(self):
        super().setUp()
        self.exchange.drift = 0
        self.data._stream.unsubscribe_batch = AsyncMock()
        self.data._stream.finish = AsyncMock()
        self.addAsyncCleanup(self.data.close)
        self.data.begin_slot = AsyncMock(return_value=(BN,))
        self.data.cache.symbols_info.clear()
        self.data.cache.universe = ()
        self.ready = asyncio.Event()
        self.published = asyncio.Event()
        self.exchange.answers["GET", "/fapi/v1/exchangeInfo"] = [
            (
                200,
                {
                    "symbols": [
                        {
                            "symbol": BN,
                            "status": "TRADING",
                            "quoteAsset": "USDT",
                            "quantityPrecision": 3,
                            "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.05"}],
                        }
                    ]
                },
            )
        ]
        call = self.gateway.call
        refresh = self.data.refresh

        async def delayed(method, *args, **kwargs):
            if method == self.gateway.market_client.rest_api.exchange_information:
                await self.ready.wait()
            return await call(method, *args, **kwargs)

        async def publish(*args, **kwargs):
            result = await refresh(*args, **kwargs)
            if self.data.universe():
                self.published.set()
            return result

        self.gateway.call = delayed
        self.data.refresh = publish

    async def cycle(self):
        await asyncio.wait_for(self.engine.run_market_cycle(NOW), 3)
        self.engine.logger.exception.assert_not_called()
        self.assertEqual(self.data.universe(), (BN,))
        self.assertTrue(self.published.is_set())
        self.assertFalse(self.state.pending_symbols())
        self.assertEqual(len(self.rows("market")), 1)

    def after_decision(self, change):
        manage = self.engine.strategy.manage_position

        async def signal(*args):
            result = await manage(*args)
            if not self.ready.is_set():
                await change(result)
                self.ready.set()
            return result

        self.engine.strategy.manage_position = signal

    async def profit_turns_down_while_waiting(self, volume, price=99):
        start = self.exchange.server // DAY * DAY
        self.data._latest_klines[BN] = (
            self.exchange.server,
            (start, 100, 116, 95, 116, 5),
        )
        self.data.oi_5m = AsyncMock(return_value=[{"sumOpenInterest": 150}])
        self.data.oi_history = AsyncMock(return_value=[])

        async def change(result):
            self.assertIsNotNone(result.intent.take_profit_stage)
            self.exchange.server += 1
            self.data._latest_klines[BN] = (
                self.exchange.server,
                (start, 100, 116, 95, price, volume),
            )

        self.after_decision(change)
        await self.cycle()
        self.assertEqual(self.rows("market")[0]["price"], price)

    async def test_reversal_becomes_valid_while_waiting_for_rules(self):
        self.reverse_observation(80, stale=False)
        await self.profit_turns_down_while_waiting(6)
        self.assertEqual(
            [row["action"] for row in self.rows("trades")], ["CLOSE", "OPEN"]
        )
        self.assertEqual(self.rows("trades")[0]["close_reason"], "反向信号")

    async def test_expired_observation_cannot_reverse_after_rule_wait(self):
        self.reverse_observation(80, stale=False)
        await self.profit_turns_down_while_waiting(30)
        self.assertNotIn(BN, self.state.snapshot().observations)
        self.assertFalse(self.exchange.orders)
        self.assertIn(BN, self.state.snapshot().positions)

    async def reverse_with_late_rules(self, price, *, stale=False):
        self.tick(99)
        self.reverse_observation(80, stale=stale)

        def closed(*args, **kwargs):
            self.tick(price)
            self.ready.set()

        self.notifications.send.side_effect = closed
        await self.cycle()

    async def test_late_rules_allow_reversal_only_after_confirmed_exit(self):
        await self.reverse_with_late_rules(99)
        self.assertEqual(
            [row["action"] for row in self.rows("trades")], ["CLOSE", "OPEN"]
        )
        self.assertEqual(
            [p["positionSide"][0] for p in self.exchange.orders], ["LONG", "SHORT"]
        )

    async def test_late_rules_must_not_reopen_on_changed_reversal(self):
        await self.reverse_with_late_rules(101)
        self.assert_closed(1)
        self.assertNotIn(("GET", ACCOUNT), self.exchange.calls)

    async def rules_during_close(self, price):
        self.tick(99)
        self.reverse_observation(80, stale=True)
        prepare = self.engine.executor.prepare

        async def close(intent, **kwargs):
            if intent.kind == ActionKind.CLOSE:
                self.ready.set()
                await self.published.wait()
                self.tick(price)
            return await prepare(intent, **kwargs)

        self.engine.executor.prepare = close
        await self.cycle()
        self.assertEqual(self.gateway.clock.signal_revision, 0)

    async def test_delayed_oi_remains_eligible_when_rules_arrive_during_close(self):
        await self.rules_during_close(99)
        self.assertEqual([r["action"] for r in self.rows("trades")], ["CLOSE", "OPEN"])

    async def test_rule_arrival_during_close_does_not_authorize_changed_quote(self):
        await self.rules_during_close(101)
        self.assert_closed(1)
        self.assertNotIn(("GET", ACCOUNT), self.exchange.calls)

    async def test_metadata_wait_does_not_require_current_oi_for_normal_reversal(self):
        await self.reverse_with_late_rules(99, stale=True)
        self.assertEqual([r["action"] for r in self.rows("trades")], ["CLOSE", "OPEN"])

    async def test_time_correction_still_rejects_delayed_reversal_oi(self):
        self.exchange.answers["POST", ORDER] = [REJECT]
        self.tick(99)
        self.reverse_observation(80, stale=True)
        prepare = self.engine.executor.prepare

        async def close(intent, **kwargs):
            self.ready.set()
            await self.published.wait()
            return await prepare(intent, **kwargs)

        self.engine.executor.prepare = close
        await self.cycle()
        self.assert_rejected(1)
        self.assertNotEqual(self.gateway.clock.signal_revision, 0)

    async def test_clock_recovery_while_waiting_cannot_turn_add_into_oi_close(self):
        self.exchange.positions[0]["entryPrice"] = "110"
        self.seed(held(entry_price=110, stop_loss=90))
        self.tick(96)
        self.exchange.drift = -20_000
        self.exchange.answers["GET", TIME] = [(200, {})]
        boundary = self.exchange.server // 300_000 * 300_000
        oi = {"timestamp": boundary, "sumOpenInterest": 50}
        self.exchange.answers["GET", "/futures/data/openInterestHist"] = [(200, [oi])]
        with patch("trading.markets.binance.clock.time") as clock:
            clock.monotonic_ns.return_value = time.monotonic_ns()
            clock.time.side_effect = lambda: (
                (self.exchange.server + self.exchange.drift) / 1000
            )

            async def correct(result):
                self.assertEqual(result.intent.kind, ActionKind.ADD)
                self.assertEqual(result.inputs.oi_5m, "unavailable")
                self.exchange.server += 6000
                clock.monotonic_ns.return_value += 6_000_000_000
                self.assertTrue(await self.gateway.clock.sync())

            self.after_decision(correct)
            await self.cycle()
            self.assertEqual(self.gateway.clock.signal_revision, 1)
            self.assert_rejected(0)
            self.assertEqual(self.rows("market")[0]["intent"], "ADD")
            self.assertEqual(self.data.cached_current_oi(BN), 50)
            del self.data.begin_slot
            self.data._stream.disconnected = asyncio.Event()
            await self.data.begin_slot((BN,), time.monotonic() + 55)
            self.exchange.server += 100
            clock.monotonic_ns.return_value += 100_000_000
            self.tick(96)
            self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
            await self.flush()
            self.assert_closed(1)
            self.assertEqual(self.rows("trades")[0]["close_reason"], "OI止损")

    async def test_resumed_exit_uses_latest_observation_for_cooldown(self):
        original = held(tp_count=1, take_profit=110, stop_loss=90)
        self.state.commit_fill(
            BN,
            None,
            None,
            None,
            durable=False,
            clear_position=False,
            pending_holding=PendingHolding(action="CLOSE", position=original),
            verified_holding=None,
        )
        self.data.require_position_recovery(BN)
        self.exchange.answers["GET", POSITIONS] = [requests.Timeout("offline")]
        self.data.positions_for_recovery = AsyncMock(
            wraps=self.data.positions_for_recovery
        )
        await self.profit_turns_down_while_waiting(30, 104)
        self.assert_closed(1)
        self.data.positions_for_recovery.assert_awaited_once_with(BN)
        self.assertTrue(self.rows("market")[0]["exit_only"])
        self.assertEqual(self.rows("trades")[0]["position_id"], original.position_id)
        obs = self.state.snapshot().observations.get(BN)
        self.assertIsNotNone(obs)
        self.assertTrue(obs.is_reopen_cooldown_active(NOW.timestamp() + 300))
        self.assertEqual(obs.earliest_open_timestamp, NOW.timestamp() + 86400)

    async def stop_rejected_before_rules(self, *, changed=False):
        self.exchange.answers["POST", ORDER] = [REJECT]
        retry = self.engine.executor.prepare_retry

        async def revalidate(order, prior):
            self.assertIsNone(order.quantity_step)
            self.ready.set()
            await self.published.wait()
            if changed:
                self.exchange.positions[0]["positionAmt"] = "1"
            return await retry(order, prior)

        self.engine.executor.prepare_retry = revalidate
        await self.cycle()
        self.assertEqual(self.exchange.calls.count(("GET", TIME)), 2)

    async def test_stop_retry_keeps_client_id_when_only_step_arrives(self):
        await self.stop_rejected_before_rules()
        self.assert_closed(2)

    async def test_stop_retry_still_denied_when_amount_changed_with_step(self):
        await self.stop_rejected_before_rules(changed=True)
        self.assert_rejected(1)

    async def test_stop_retry_uses_the_late_grid_without_rounding_the_position(self):
        self.exchange.positions[0]["positionAmt"] = "0.53"
        await self.stop_rejected_before_rules()
        self.assert_rejected(1)
        self.assertEqual(self.exchange.orders[0]["quantity"], ["0.53"])

    async def test_stop_retry_respects_late_maximum(self):
        _, response = self.exchange.answers["GET", "/fapi/v1/exchangeInfo"][0]
        response["symbols"][0]["filters"][0]["maxQty"] = "1.50"
        await self.stop_rejected_before_rules()
        self.assert_rejected(1)
