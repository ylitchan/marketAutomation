import asyncio
import concurrent.futures
import threading
from unittest.mock import patch

import requests

from tests.fixtures.binance_time import (
    MISSING,
    ORDER,
    POSITIONS,
    REJECT,
    BinanceTimeCase,
)
from tests.fixtures.history import BN
from trading.engine.scanner import ScanOutcome


class ClockRecoveryTests(BinanceTimeCase):
    async def test_lost_response_then_clock_failure_only_queries_original_after_restart(
        self,
    ):
        self.exchange.drift = 0

        def lose():
            self.exchange.fill()
            return requests.Timeout("lost response")

        self.exchange.answers["POST", ORDER] = [lose]
        self.exchange.answers["GET", ORDER] = [REJECT, REJECT]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertTrue(self.state.pending_order(BN))
        self.assertFalse(self.rows("trades"))
        self.exchange.answers.clear()
        self.start()
        self.connect()
        self.assertIsNotNone(self.state.pending_order(BN))
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        self.assert_closed(1)

    async def test_lost_retry_response_preserves_pending(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [REJECT, requests.Timeout("lost retry")]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertEqual(self.exchange.calls.count(("GET", ORDER)), 1)
        self.assertTrue(self.state.pending_order(BN))
        self.assertFalse(self.rows("trades"))
        self.exchange.fill()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        self.assert_closed(2)

    async def test_query_time_error_breaks_prior_absence_evidence(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [(200, {"status": "NEW"})]
        self.exchange.answers["GET", ORDER] = [
            MISSING,
            MISSING,
            REJECT,
            MISSING,
            MISSING,
            MISSING,
        ]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.exchange.positions = []
        for _ in range(3):
            self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertFalse(self.rows("trades"))

    async def test_revalidation_cancelled_before_retry_does_not_send_again(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [REJECT]
        waiting = asyncio.Event()
        release = asyncio.Event()
        original = self.gateway.position_amount

        async def amount(*args):
            if self.exchange.orders:
                waiting.set()
                await release.wait()
            return await original(*args)

        self.gateway.position_amount = amount
        task = asyncio.create_task(self.process())
        try:
            await asyncio.wait_for(waiting.wait(), 2)
            task.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assert_rejected(1)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    async def test_first_rejection_while_scan_is_cancelled_has_no_retry(self):
        self.exchange.drift = 0
        self.exchange.answers["POST", ORDER] = [REJECT]
        waiting = asyncio.Event()
        release = asyncio.Event()
        original = self.gateway.submit

        async def submit(*args, **kwargs):
            waiting.set()
            await release.wait()
            return await original(*args, **kwargs)

        self.gateway.submit = submit
        task = asyncio.create_task(self.process())
        await asyncio.wait_for(waiting.wait(), 2)
        task.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_rejected(1)

    async def test_immediate_lookup_clock_rejection_never_repeats_lost_submit(self):
        def lost():
            self.exchange.fill()
            return requests.ConnectionError("lost")

        self.exchange.answers["POST", ORDER] = [lost]
        self.exchange.answers["GET", ORDER] = [REJECT]
        await self.stop()
        self.assert_closed(1)
        self.assertEqual(self.exchange.calls.count(("GET", ORDER)), 2)

    async def test_cancel_during_second_submit_preserves_confirmed_fill(self):
        self.exchange.answers["POST", ORDER] = [REJECT]
        started = asyncio.Event()
        release = asyncio.Event()
        original = self.gateway.submit

        async def submit(*args, **kwargs):
            response = await original(*args, **kwargs)
            started.set()
            await release.wait()
            return response

        self.gateway.submit = submit
        task = asyncio.create_task(self.process())
        try:
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        await self.flush()
        self.assert_closed(2)

    async def test_clock_recheck_failure_at_postfill_does_not_lose_receipt_or_resubmit(
        self,
    ):
        self.exchange.answers["GET", POSITIONS] = [None, REJECT, REJECT]
        await self.stop()
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertEqual(self.rows("trades")[0]["close_status"], "unknown")
        self.assertFalse(self.state.pending_symbols())
        self.start()
        self.assertIsNotNone(self.state.pending_holding(BN))

    async def test_retry_blocked_if_cancelled_while_waiting_for_request_worker(self):
        loop = asyncio.get_running_loop()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(pool)
        self.addCleanup(pool.shutdown)
        hold = threading.Event()
        original = self.gateway.position_amount
        queued = asyncio.Event()

        async def position(*a, **kw):
            result = await original(*a, **kw)
            if self.exchange.orders:
                loop.run_in_executor(None, hold.wait, 3)
            return result

        self.gateway.position_amount = position
        orig = pool.submit

        def submit(*a, **kw):
            future = orig(*a, **kw)
            if (
                self.exchange.orders
                and self.exchange.calls.count(("GET", POSITIONS)) == 2
                and a[0] != hold.wait
            ):
                queued.set()
            return future

        self.exchange.answers["POST", ORDER] = [REJECT]
        with patch.object(pool, "submit", side_effect=submit):
            task = asyncio.create_task(self.process())
            try:
                await asyncio.wait_for(queued.wait(), 2)
                task.cancel()
                await asyncio.sleep(0)
                hold.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                hold.set()
                await asyncio.gather(task, return_exceptions=True)
        self.assert_rejected(1)

    async def test_clock_correction_does_not_rescue_previous_missing_evidence_on_exposure_check(
        self,
    ):
        self.exchange.answers["POST", ORDER] = [(200, {"status": "NEW"})]
        self.exchange.answers["GET", ORDER] = [MISSING] * 5
        self.exchange.answers["GET", "/papi/v1/um/openOrders"] = [REJECT]
        self.assertEqual(await self.stop(), ScanOutcome.PENDING)
        self.exchange.positions = []
        for _ in range(3):
            self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertFalse(self.state.pending_symbols() or self.rows("trades"))
        self.assertEqual(len(self.exchange.orders), 1)

    async def test_no_late_retry_after_request_times_out_in_queue(self):
        loop = asyncio.get_running_loop()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(pool)
        self.addCleanup(pool.shutdown)
        hold = threading.Event()
        original = self.gateway.position_amount
        queued = asyncio.Event()

        async def position(*a, **kw):
            result = await original(*a, **kw)
            if self.exchange.orders:
                self.gateway.API_TIMEOUT_SECONDS = 0.1
                loop.run_in_executor(None, hold.wait, 3)
                queued.set()
            return result

        self.gateway.position_amount = position
        self.exchange.answers["POST", ORDER] = [REJECT]
        task = asyncio.create_task(self.process())
        try:
            await asyncio.wait_for(queued.wait(), 2)
            await asyncio.wait_for(task, 2)
        finally:
            hold.set()
            await asyncio.gather(task, return_exceptions=True)
            await loop.run_in_executor(None, lambda: None)
        self.assertEqual(len(self.exchange.orders), 1)
        self.assertFalse(self.rows("trades"))
        self.assertFalse(self.state.pending_symbols())
        self.start()
        self.connect()
        self.assertFalse(self.state.pending_symbols())
        await self.stop()
        self.assertEqual(len(self.exchange.orders), 2)
        self.assertNotEqual(
            self.exchange.orders[0]["newClientOrderId"],
            self.exchange.orders[1]["newClientOrderId"],
        )
        self.assertEqual(len(self.rows("trades")), 1)

    async def test_timeout_after_dispatch_preserves_original_until_trade_is_known(self):
        hold = threading.Event()
        submitted = asyncio.Event()
        loop = asyncio.get_running_loop()
        finished = asyncio.Event()

        def delay():
            loop.call_soon_threadsafe(submitted.set)
            hold.wait(3)
            body = self.exchange.fill()
            loop.call_soon_threadsafe(finished.set)
            return 200, body

        self.exchange.answers["POST", ORDER] = [REJECT, delay]
        self.exchange.answers["GET", ORDER] = [(200, {"status": "NEW"})]
        original = self.gateway.position_amount

        async def position(*args):
            amount = await original(*args)
            if self.exchange.orders:
                self.gateway.API_TIMEOUT_SECONDS = 0.15
            return amount

        self.gateway.position_amount = position
        try:
            task = asyncio.create_task(self.process())
            await asyncio.wait_for(submitted.wait(), 2)
            self.assertEqual(await asyncio.wait_for(task, 2), ScanOutcome.PENDING)
            self.assertIsNotNone(self.state.pending_order(BN))
        finally:
            hold.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.wait_for(finished.wait(), 2)
        self.start()
        self.connect()
        self.assertIsNotNone(self.state.pending_order(BN))
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        self.assert_closed(2)
