import asyncio
from dataclasses import replace
from unittest.mock import Mock, patch

import requests
from binance_common.utils import get_signature

from tests.fixtures.binance_time import (
    MISSING,
    ORDER,
    POSITIONS,
    REJECT,
    BinanceTimeCase,
)
from tests.fixtures.history import BN, NOW
from trading.domain.order import (
    ActionKind,
    ExecutionResult,
    ExecutionStatus,
    TradeIntent,
)
from trading.engine.scanner import ScanOutcome


class DispatchEvidenceTests(BinanceTimeCase):
    def restart(self):
        self.start()
        self.connect()

    def queried_ids(self):
        return [
            params["origClientOrderId"][0]
            for path, params in self.exchange.signed
            if path == ORDER and "origClientOrderId" in params
        ]

    async def assert_no_lookup(self, posts=0):
        self.exchange.answers["GET", ORDER] = [MISSING]
        self.assertEqual(await self.stop(), ScanOutcome.PROCESSED)
        self.assertNotIn(("GET", ORDER), self.exchange.calls)
        self.assert_rejected(posts)

    async def test_invalid_local_order_parameters_cannot_reach_the_sdk(self):
        with patch(
            "trading.markets.binance.gateway.NewUmOrderSideEnum",
            side_effect=ValueError("invalid side"),
        ) as side:
            await self.assert_no_lookup()
        side.assert_called_once_with("SELL")

    async def test_sdk_rejections_require_an_explicit_code(self):
        self.exchange.answers["POST", ORDER] = [
            (400, {"code": code, "msg": "offline"}) for code in (-1199, -1100, -2023)
        ]
        for count in (1, 2):
            await self.assert_no_lookup(count)
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.assertEqual(len(self.exchange.orders), 3)
        self.assertEqual(
            self.queried_ids(), self.exchange.orders[-1]["newClientOrderId"]
        )
        self.assertFalse(self.rows("trades"))

    async def test_malformed_order_blocked_before_authorization_keeps_holding(self):
        session = self.gateway.papi_client.rest_api._session
        sign = session.auth
        blocked = []

        def malformed(request):
            if request.method == "POST":
                blocked.append(self.state.pending_order(BN).client_order_id)
                request.body = b"unexpected"
            return sign(request)

        with patch.object(session, "auth", malformed):
            await self.assert_no_lookup()
        self.assertEqual(len(blocked), 1)
        self.restart()
        self.assert_rejected(0)
        self.tick(103)
        boundary = self.exchange.server // 300000 * 300000
        self.data.cache.oi_5m[BN] = [{"timestamp": boundary, "sumOpenInterest": 200}]
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assert_rejected(0)
        self.tick(85)
        await self.stop()
        self.assert_closed(1)
        self.assertNotEqual(self.exchange.orders[0]["newClientOrderId"], blocked)

    async def assert_uncertain_sdk_call(self, error):
        self.exchange.answers["GET", ORDER] = [MISSING]
        api = self.gateway.papi_client.rest_api
        with patch.object(api, "new_um_order", side_effect=error) as submit:
            outcome = await self.stop()
        submit.assert_called_once()
        client_id = submit.call_args.kwargs["new_client_order_id"]
        self.assertEqual(self.queried_ids(), [client_id])
        self.assertEqual(outcome, ScanOutcome.PENDING)
        self.restart()
        self.assertEqual(self.state.pending_order(BN).client_order_id, client_id)
        self.assertIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.rows("trades"))
        self.notifications.send.assert_not_awaited()

    async def test_sdk_timeout_without_signing_is_not_queue_expiration(self):
        await self.assert_uncertain_sdk_call(TimeoutError())

    async def test_sdk_cancellation_without_signing_is_not_proof_of_non_delivery(self):
        await self.assert_uncertain_sdk_call(asyncio.CancelledError())

    async def test_sdk_value_error_is_not_local_signature_validation(self):
        await self.assert_uncertain_sdk_call(ValueError("币安签名参数格式异常"))

    async def test_lost_response_then_zero_fill_resolves_only_original_order(self):
        self.exchange.answers["POST", ORDER] = [requests.ConnectionError("lost")]
        self.exchange.answers["GET", ORDER] = [MISSING]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        [order] = self.exchange.orders
        client_id = order["newClientOrderId"][0]
        self.restart()
        reply = {"status": "CANCELED", "executedQty": "0.000", "symbol": BN}
        self.exchange.answers["GET", ORDER] = [
            (200, reply | {"clientOrderId": "at-other"}),
            (200, reply | {"clientOrderId": client_id, "executedQty": "bad"}),
            (200, reply | {"clientOrderId": client_id}),
        ]
        for _ in range(2):
            self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertEqual(self.queried_ids(), [client_id] * 4)
        await self.flush()
        self.assert_rejected(1)
        self.restart()
        self.assert_rejected(1)
        await self.stop()
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertNotEqual(self.exchange.orders[-1]["newClientOrderId"], [client_id])
        [trade] = self.rows("trades")
        self.assertEqual(
            trade["execution_id"], self.exchange.orders[-1]["newClientOrderId"][0]
        )

    async def test_terminal_partial_fill_after_network_error_settles_once(self):
        def partial():
            self.exchange.positions[0]["positionAmt"] = "1.25"
            return 200, {
                "clientOrderId": self.exchange.orders[0]["newClientOrderId"][0],
                "status": "EXPIRED_IN_MATCH",
                "executedQty": "0.75",
                "cumQuote": "63.75",
            }

        self.exchange.answers["POST", ORDER] = [requests.Timeout("lost")]
        self.exchange.answers["GET", ORDER] = [partial]
        self.assertEqual(await self.stop(), ScanOutcome.PROCESSED)
        [order] = self.exchange.orders
        self.assertEqual(self.queried_ids(), order["newClientOrderId"])
        self.notifications.send.assert_awaited_once()
        self.restart()
        await self.flush()
        self.assertFalse(self.state.pending_symbols())
        self.assertIn(BN, self.state.snapshot().positions)
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], order["newClientOrderId"][0])
        self.assertEqual((trade["quantity"], trade["fill_price"]), (0.75, 85))
        self.assertEqual(
            (trade["close_status"], trade["remaining_quantity"]), ("partial", 1.25)
        )

    async def prewrite(self):
        intent = TradeIntent(ActionKind.CLOSE, BN, self.state.position(BN), 85)
        order = await self.engine.executor.prepare(intent)
        order = replace(order, client_order_id="at-prewritten")
        self.state.remember_order(order, durable=True)
        return order

    async def test_crash_after_prewrite_and_repeated_missing_with_holding_stays_pending(
        self,
    ):
        order = await self.prewrite()
        self.restart()
        self.exchange.answers["GET", ORDER] = [MISSING] * 4
        for _ in range(4):
            self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(self.queried_ids(), [order.client_order_id] * 4)
        self.assertFalse(self.exchange.orders)
        self.assertIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.notifications.send.assert_not_awaited()

    async def test_receipt_after_restart_needs_only_remaining_holding(self):
        order = await self.prewrite()
        fill = ExecutionResult(
            ExecutionStatus.FILLED, executed_quantity=1, fill_price=85
        )
        self.state.record_receipt(order, fill, NOW)
        self.restart()
        self.exchange.positions[0]["positionAmt"] = "1"
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        self.assertFalse(self.exchange.orders or self.queried_ids())
        self.assertFalse(self.state.pending_symbols())
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], order.client_order_id)
        self.assertEqual((trade["quantity"], trade["remaining_quantity"]), (1, 1))

    async def test_cancel_during_clock_check_before_submission_keeps_holding(self):
        sync = self.gateway.clock.sync
        interrupted = []

        async def cancel(**kwargs):
            if self.state.pending_order(BN) and not interrupted:
                interrupted.append(self.state.pending_order(BN).client_order_id)
                raise asyncio.CancelledError
            return await sync(**kwargs)

        with patch.object(self.gateway.clock, "sync", cancel):
            await self.assert_no_lookup()
        self.assertEqual(len(interrupted), 1)

    async def test_cancel_during_resync_does_not_unconfirm_clock_rejection(self):
        sync = self.gateway.clock.sync

        async def cancel(*, rejected=None):
            if rejected is not None:
                raise asyncio.CancelledError
            return await sync()

        self.exchange.answers["POST", ORDER] = [REJECT]
        with patch.object(self.gateway.clock, "sync", cancel):
            await self.assert_no_lookup(1)

    async def test_worker_unavailable_before_sdk_keeps_holding(self):
        loop = asyncio.get_running_loop()
        run = loop.run_in_executor
        refused = []

        def unavailable(*args):
            if self.state.pending_order(BN) and not refused:
                refused.append(self.state.pending_order(BN).client_order_id)
                raise RuntimeError("executor unavailable")
            return run(*args)

        with patch.object(loop, "run_in_executor", unavailable):
            await self.assert_no_lookup()
        self.assertEqual(len(refused), 1)

    async def test_final_signal_check_error_after_rejection_cannot_retry(self):
        def fail_at_signing():
            self.data.retry_quote = Mock(side_effect=ValueError("invalid"))

        self.exchange.answers["POST", ORDER] = [REJECT]
        self.exchange.answers["GET", POSITIONS] = [None, fail_at_signing]
        await self.assert_no_lookup(1)
        self.data.retry_quote.assert_called_once()

    async def test_local_signer_failure_cannot_have_reached_transport(self):
        def sign(configuration, query, signer):
            if "newClientOrderId=" in query:
                raise ValueError("local signer unavailable")
            return get_signature(configuration, query, signer)

        with patch("trading.markets.binance.gateway.get_signature", sign):
            await self.assert_no_lookup()

    async def test_after_signing_transport_value_error_still_needs_original_order(self):
        self.exchange.answers["POST", ORDER] = [ValueError("local signer unavailable")]
        self.exchange.answers["GET", ORDER] = [MISSING]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        [order] = self.exchange.orders
        self.assertEqual(self.queried_ids(), order["newClientOrderId"])
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order["newClientOrderId"][0]
        )
        self.assertFalse(self.rows("trades"))
        self.notifications.send.assert_not_awaited()

    async def test_conflicting_rejection_is_not_proof_of_zero_execution(self):
        order = await self.prewrite()
        rejected = {"clientOrderId": order.client_order_id, "status": "REJECTED"}
        self.exchange.answers["GET", ORDER] = [
            (200, rejected | {"executedQty": "0.5"}),
            (200, rejected | {"executedQty": "bad"}),
            (200, rejected | {"executedQty": "0"}),
        ]
        for _ in range(2):
            self.assertEqual(await self.process(), ScanOutcome.PENDING)
            self.assertEqual(
                self.state.pending_order(BN).client_order_id, order.client_order_id
            )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertEqual(self.queried_ids(), [order.client_order_id] * 3)
        await self.flush()
        self.assert_rejected(0)

    async def test_explicit_null_execution_does_not_confirm_a_rejection(self):
        order = await self.prewrite()
        rejected = {"clientOrderId": order.client_order_id, "status": "REJECTED"}
        self.exchange.answers["GET", ORDER] = [
            (200, rejected | {"executedQty": None}),
            (200, rejected | {"executedQty": "0"}),
        ]
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assert_rejected(0)

    async def test_local_rejection_survives_resolution_write_failure(self):
        append = self.state.journal.append

        def failed(event):
            if event["type"] == "resolved":
                raise OSError("fixture resolution unavailable")
            append(event)

        with (
            patch.object(self.state.journal, "append", failed),
            patch(
                "trading.markets.binance.gateway.NewUmOrderSideEnum",
                side_effect=ValueError("invalid side"),
            ),
        ):
            await self.stop()
        self.assertFalse(self.exchange.orders or self.queried_ids())
        self.restart()
        self.assert_rejected(0)
        await self.stop()
        self.assert_closed(1)

    async def test_explicit_venue_rejection_never_turns_into_a_ghost_order_on_disk_error(
        self,
    ):
        self.exchange.answers["POST", ORDER] = [
            (200, {"status": "REJECTED", "executedQty": "0"})
        ]
        append = self.state.journal.append

        def failed(event):
            if event["type"] == "resolved":
                raise OSError("cannot append")
            append(event)

        with (
            patch.object(self.state.journal, "append", failed),
            patch("trading.state.state.replace_snapshot", side_effect=OSError("disk")),
        ):
            await self.stop()
            self.assertFalse(self.state.can_increase(BN))
            self.assertFalse(self.exchange.filled)
        self.state.retry_snapshot()
        self.restart()
        self.assert_rejected(1)
        self.assertTrue(self.state.can_increase(BN))
        self.assertFalse(self.queried_ids())

    async def test_positive_quote_amount_contradicts_zero_execution(self):
        order = await self.prewrite()
        for status in ("REJECTED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH"):
            with self.subTest(status=status):
                self.exchange.answers["GET", ORDER] = [
                    (
                        200,
                        {
                            "clientOrderId": order.client_order_id,
                            "status": status,
                            "executedQty": "0",
                            "cumQuote": "42.50",
                        },
                    )
                ]
                self.assertEqual(await self.process(), ScanOutcome.PENDING)
                self.assertEqual(
                    self.state.pending_order(BN).client_order_id, order.client_order_id
                )
                self.assertFalse(self.rows("trades") or self.exchange.orders)
        self.exchange.answers["GET", ORDER] = [
            (
                200,
                {
                    "clientOrderId": order.client_order_id,
                    "status": "CANCELED",
                    "executedQty": "0",
                    "cumQuote": "0.00",
                },
            )
        ]
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assert_rejected(0)

    async def test_quantity_rejections_not_transport_losses_release_the_holding(self):
        self.exchange.answers["POST", ORDER] = [
            (400, {"code": code, "msg": "quantity filter"})
            for code in (-4004, -4005, -4023, -4164, -4999)
        ]
        for count in range(1, 5):
            await self.assert_no_lookup(count)
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.assertEqual(
            self.queried_ids(), self.exchange.orders[-1]["newClientOrderId"]
        )
        self.assertFalse(self.rows("trades"))

    async def test_oversized_full_exit_rejection_and_lost_response_are_distinct(self):
        self.exchange.positions[0]["positionAmt"] = "1000"
        rule = {
            "filterType": "MARKET_LOT_SIZE",
            "maxQty": "500",
            "minQty": "0.001",
            "stepSize": "0.001",
        }
        contract = {
            "symbol": BN,
            "quoteAsset": "USDT",
            "status": "TRADING",
            "quantityPrecision": 3,
            "quotePrecision": 8,
            "filters": [rule],
        }
        self.exchange.answers["GET", "/fapi/v1/exchangeInfo"] = [
            (200, {"symbols": [contract]})
        ]
        self.assertTrue(await self.data.refresh(NOW))
        self.exchange.answers["POST", ORDER] = [
            (400, {"code": -4005, "msg": "max quantity"}),
            requests.Timeout("unconfirmed"),
        ]
        await self.assert_no_lookup(1)
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.assertEqual(
            [o["quantity"] for o in self.exchange.orders], [["1000.0"], ["1000.0"]]
        )
        self.assertEqual(
            self.queried_ids(), self.exchange.orders[-1]["newClientOrderId"]
        )
        self.assertFalse(self.rows("trades"))
