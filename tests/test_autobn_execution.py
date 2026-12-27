import asyncio
import datetime
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import requests

import autoTrade_pm_refactored as t

SYMBOL = "TESTUSDT"
NOW = datetime.datetime(2026, 12, 15, tzinfo=datetime.UTC)


def missing():
    return t.BadRequestError("Order does not exist", -2013)


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        self.path.write_text("{}")
        self.state = self.reload()
        self.api = Mock(_session=requests.Session())
        self.addCleanup(self.api._session.close)
        self.gateway = t.BinanceGateway(
            market_client=Mock(), papi_client=Mock(rest_api=self.api)
        )
        self.api.query_um_order = Mock(side_effect=missing())
        self.api.query_all_current_um_open_orders = Mock(return_value=[])
        self.api.query_all_current_um_open_algo_orders = Mock(return_value=[])
        self.api.query_um_position_information = Mock(return_value=[])
        self.gateway.call = AsyncMock(side_effect=lambda fn, **kw: fn(**kw))
        self.data = t.BinanceMarketData(self.gateway, Mock())
        self.executor = t.BinanceExecutor(self.gateway, self.data, Mock())
        self.notifications = Mock(send=AsyncMock())
        self.engine = t.TradingEngine(
            t.AUTOBN(self.data),
            self.executor,
            self.state,
            self.notifications,
            Mock(),
            Mock(),
            Mock(),
        )
        self.held = t.Position(
            take_profit=110,
            stop_loss=90,
            position_side=t.PositionSide.LONG,
            entry_price=100,
            name=SYMBOL,
            date=20261201,
            strategy=(t.StrategyTag.BZ,),
            tp_count=3,
            guard=t.OIStop(open_interest=100),
        )
        self.state.apply(t.StatePatch(positions=((SYMBOL, self.held),)))
        self.order = t.PreparedOrder(
            t.TradeIntent(t.ActionKind.ADD, SYMBOL, self.held, 90),
            1,
            90,
            100,
            client_order_id="at-test",
        )
        self.context = t.MarketContext(now=NOW)

    def reload(self):
        state = t.TradingState("AUTOBN", self.path)
        state.load()
        return state

    async def scan(self):
        return await self.engine.process_instrument(SYMBOL, self.context)

    async def test_open_and_add_require_mark_strictly_inside_rails(self):
        self.data.precision = Mock(return_value=Decimal("0.001"))
        self.gateway.account = AsyncMock(
            return_value={"available": 1000, "equity": 1000, "maintenance": 0}
        )
        mark = self.gateway.market_client.rest_api.mark_price
        leverage = self.api.change_um_initial_leverage
        leverage.return_value = {"leverage": 5}
        for side, stop, target in (
            (t.PositionSide.LONG, 90, 110),
            (t.PositionSide.SHORT, 110, 90),
        ):
            held = self.held.model_copy(
                update={"position_side": side, "stop_loss": stop, "take_profit": target}
            )
            for kind in (t.ActionKind.OPEN, t.ActionKind.ADD):
                self.gateway.positions = AsyncMock(
                    return_value=[]
                    if kind == t.ActionKind.OPEN
                    else [{"symbol": SYMBOL, "positionSide": side.value}]
                )
                intent = t.TradeIntent(kind, SYMBOL, held, 100)
                for price in (89.99, 90, 110, 110.01, "NaN", "Infinity"):
                    with self.subTest(side=side, kind=kind, price=price):
                        mark.return_value = {"markPrice": price}
                        leverage.reset_mock()
                        self.assertIsNone(await self.executor.prepare(intent))
                        leverage.assert_not_called()
                mark.return_value = {"markPrice": "100"}
                order = await self.executor.prepare(intent)
                self.assertEqual((order.quantity, order.price), (1, 100))
                leverage.assert_called_once()
                for field in ("stop_loss", "take_profit"):
                    invalid = held.model_copy(update={field: float("inf")})
                    self.assertIsNone(
                        await self.executor.prepare(replace(intent, position=invalid))
                    )

    async def test_first_protection_only_after_confirmed_fill_and_reload(self):
        self.assertNotIn("stop_atr_sign", self.state.serialize()["POSITIONS"][SYMBOL])
        held = self.held.model_copy(update={"stop_atr_sign": 1, "tp_count": 0})
        self.state.apply(t.StatePatch(positions=((SYMBOL, held),)))
        intent = t.TradeIntent(t.ActionKind.CLOSE, SYMBOL, held, 110, 2, 0.7, "first")
        order = replace(self.order, intent=intent)
        self.state.remember_order(order, durable=True)
        self.state.save()
        restored = self.reload()
        self.assertEqual(restored.pending_order(SYMBOL).intent.position.stop_atr_sign, 1)
        self.assertEqual(restored.snapshot().positions[SYMBOL].stop_atr_sign, 1)
        for status in (t.ExecutionStatus.UNKNOWN, t.ExecutionStatus.FAILED):
            await self.engine._finish_execution(order, t.ExecutionResult(status), self.context)
            self.assertEqual(self.state.snapshot().positions[SYMBOL], held)
        self.held = held
        await self.close(0.7, 1, "first")
        after = self.reload().snapshot().positions[SYMBOL]
        self.assertEqual((after.stop_loss, after.stop_atr_sign, after.tp_count), (105, 1, 1))

    async def test_missing_twice_no_orders_no_position_resolves_across_restart(self):
        self.state.remember_order(self.order, durable=True)
        self.state.save()
        self.assertEqual(await self.scan(), t.ScanOutcome.PENDING)
        self.api.query_all_current_um_open_orders.assert_not_called()
        self.assertEqual(await self.scan(), t.ScanOutcome.PROCESSED)
        self.api.query_all_current_um_open_orders.assert_called_once_with(
            symbol=SYMBOL, recv_window=60000
        )
        self.api.query_um_position_information.assert_called_once()
        for state in (self.state, self.reload()):
            self.assertIsNone(state.pending_order(SYMBOL))
            self.assertNotIn(SYMBOL, state.snapshot().positions)
        self.notifications.send.assert_not_awaited()
        self.engine.records.enqueue_close.assert_not_called()
        self.api.new_um_order.assert_not_called()

    async def test_uncertain_evidence_keeps_pending(self):
        for orders, positions in (
            ([{"symbol": SYMBOL, "clientOrderId": "at-test"}], []),
            ([{}], []),
            (None, []),
            (TimeoutError(), []),
            ([], TimeoutError()),
            ([], None),
            ([], [{}]),
            ([], [{"symbol": SYMBOL, "positionSide": "LONG", "positionAmt": "1"}]),
            ([], [{"symbol": SYMBOL, "positionSide": "LONG", "positionAmt": None}]),
            ([], [{"symbol": SYMBOL, "positionSide": "SHORT", "positionAmt": "-1"}]),
            ([], [{"symbol": "OTHER", "positionSide": "LONG", "positionAmt": "0"}]),
            ([], [{"symbol": SYMBOL, "positionSide": "LONG", "positionAmt": "nan"}]),
            ([{"symbol": SYMBOL, "clientOrderId": "other"}], []),
        ):
            with self.subTest(orders=orders, positions=positions):
                self.api.query_all_current_um_open_orders = Mock(
                    side_effect=orders if isinstance(orders, Exception) else None,
                    return_value=orders,
                )
                self.api.query_um_position_information = Mock(
                    side_effect=positions if isinstance(positions, Exception) else None,
                    return_value=positions,
                )
                for _ in range(2):
                    self.assertEqual(
                        (await self.executor.reconcile(self.order)).status,
                        t.ExecutionStatus.UNKNOWN,
                    )

    async def test_timeout_or_new_id_does_not_count_as_confirmation(self):
        self.api.query_um_order.side_effect = [
            missing(),
            TimeoutError(),
            missing(),
            missing(),
        ]
        for key in ("a", "a", "a", "b"):
            result = await self.executor.reconcile(
                replace(self.order, client_order_id=key)
            )
            self.assertEqual(result.status, t.ExecutionStatus.UNKNOWN)
        self.api.query_all_current_um_open_orders.assert_not_called()

    async def test_recheck_cancellation_propagates(self):
        await self.executor.reconcile(self.order)
        self.api.query_all_current_um_open_orders.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.reconcile(self.order)

    async def test_resolution_write_failure_preserves_pending_and_position(self):
        self.state.remember_order(self.order, durable=True)
        self.state.save()
        await self.scan()
        with patch.object(
            self.state, "_append_order_event", side_effect=OSError("disk")
        ):
            self.assertEqual(await self.scan(), t.ScanOutcome.FAILED)
        for state in (self.state, self.reload()):
            self.assertIsNotNone(state.pending_order(SYMBOL))
            self.assertEqual(state.snapshot().positions[SYMBOL], self.held)

    async def test_submit_lookup_and_restart_are_not_prior_scan_evidence(self):
        self.gateway.submit = AsyncMock(return_value={"status": "NEW"})
        self.assertEqual(
            (await self.executor.submit(self.order)).status, t.ExecutionStatus.UNKNOWN
        )
        await self.executor.reconcile(self.order)
        restarted = t.BinanceExecutor(self.gateway, self.data, Mock())
        await restarted.reconcile(self.order)
        self.api.query_all_current_um_open_orders.assert_not_called()

    async def test_live_order_resets_evidence(self):
        self.api.query_um_order.side_effect = [missing(), {"status": "NEW"}, missing()]
        for _ in range(3):
            self.assertEqual(
                (await self.executor.reconcile(self.order)).status,
                t.ExecutionStatus.UNKNOWN,
            )
        self.api.query_all_current_um_open_orders.assert_not_called()

    async def test_failed_cross_check_resets_missing_evidence(self):
        self.api.query_all_current_um_open_orders.side_effect = [TimeoutError(), []]
        self.api.query_um_position_information.return_value = [
            {"symbol": SYMBOL, "positionSide": side, "positionAmt": "0.000"}
            for side in ("LONG", "SHORT")
        ]
        self.state.remember_order(self.order, durable=True)
        for _ in range(3):
            self.assertEqual(await self.scan(), t.ScanOutcome.PENDING)
        self.assertEqual(self.api.query_all_current_um_open_orders.call_count, 1)
        self.assertEqual(await self.scan(), t.ScanOutcome.PROCESSED)
        self.assertIsNone(self.reload().pending_order(SYMBOL))

    async def test_other_error_never_clears_pending(self):
        self.api.query_um_order.side_effect = t.BadRequestError("-2013", -1021)
        self.state.remember_order(self.order, durable=True)
        for _ in range(2):
            self.assertEqual(await self.scan(), t.ScanOutcome.PENDING)
        self.api.query_all_current_um_open_orders.assert_not_called()
        self.assertIsNotNone(self.reload().pending_order(SYMBOL))

    async def test_partial_plan_that_closes_all_counts_once(self):
        await self.close(0.7, 0)
        self.assertNotIn(SYMBOL, self.state.snapshot().positions)
        self.assertIn(
            "止盈次数：** 4", self.notifications.send.await_args.args[0].content
        )

    async def test_full_plan_with_remaining_counts_once(self):
        await self.close(1, 1)
        self.assertEqual(self.state.snapshot().positions[SYMBOL].tp_count, 4)
        self.assertIn(
            "止盈次数：** 4", self.notifications.send.await_args.args[0].content
        )

    async def close(self, ratio, remaining, stage="regular"):
        intent = t.TradeIntent(
            t.ActionKind.CLOSE, SYMBOL, self.held, 110, 2, 0.7, stage
        )
        order = replace(self.order, intent=intent, price=110, ratio=ratio)
        self.state.remember_order(order, durable=True)
        result = t.ExecutionResult(t.ExecutionStatus.FILLED, 1, 110, 100, ratio, 1)
        self.gateway.position_amount = AsyncMock(return_value=(remaining, 100))
        await self.engine._finish_execution(order, result, self.context)

    async def test_algo_orders_block_resolution(self):
        self.state.remember_order(self.order, durable=True)
        self.api.query_all_current_um_open_algo_orders.return_value = [
            {"symbol": SYMBOL}
        ]
        for _ in range(2):
            self.assertEqual(await self.scan(), t.ScanOutcome.PENDING)
        self.api.query_um_position_information.assert_not_called()
        self.api.query_all_current_um_open_algo_orders.assert_called_once_with(
            symbol=SYMBOL, recv_window=60000
        )

    async def test_sdk_requires_successful_array_before_conversion(self):
        api = t.DerivativesTradingPortfolioMargin(
            config_rest_api=t.ConfigurationRestAPI(
                api_key="offline", api_secret="offline", retries=0
            )
        )
        gateway = t.BinanceGateway(market_client=Mock(), papi_client=api)
        session = api.rest_api._session
        self.addCleanup(session.close)

        def respond(request, **kwargs):
            response = requests.Response()
            response.request = request
            response.url = request.url
            response.status_code, response._content = (
                (status, body) if bad_endpoint in request.url else (200, b"[]")
            )
            return response

        with (
            patch.object(requests.adapters.HTTPAdapter, "send", side_effect=respond),
            patch.object(gateway.diagnostics, "report"),
        ):
            for bad_endpoint in (
                "/um/openOrders",
                "/um/algo/openAlgoOrders",
                "/um/positionRisk",
            ):
                for status, body in ((200, b"{}"), (300, b"[]"), (302, b"{}")):
                    with (
                        self.subTest(endpoint=bad_endpoint, status=status),
                        self.assertRaises(ValueError),
                    ):
                        await gateway.confirm_no_exposure(SYMBOL)
            bad_endpoint = "never"
            self.assertTrue(await gateway.confirm_no_exposure(SYMBOL))

    async def test_cancelled_position_check_preserves_confirmed_profit_count(self):
        self.state.save()
        with (
            patch.object(
                self.executor, "complete_result", side_effect=asyncio.CancelledError
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            await self.close(1, 1)
        for state in (self.state, self.reload()):
            self.assertEqual(state.snapshot().positions[SYMBOL].tp_count, 4)
            self.assertIsNone(state.pending_order(SYMBOL))
        self.notifications.send.assert_not_awaited()

    async def test_full_profit_notification_counts_final_fill(self):
        await self.close(1, 0)
        self.assertNotIn(SYMBOL, self.state.snapshot().positions)
        self.assertIn(
            "止盈次数：** 4", self.notifications.send.await_args.args[0].content
        )

    async def test_partial_profit_counts_once(self):
        await self.close(0.7, 1)
        self.assertEqual(self.state.snapshot().positions[SYMBOL].tp_count, 4)
        self.assertIn(
            "止盈次数：** 4", self.notifications.send.await_args.args[0].content
        )

    async def test_full_stop_does_not_count(self):
        await self.close(1, 0, None)
        self.assertIn(
            "止盈次数：** 3", self.notifications.send.await_args.args[0].content
        )

    async def test_notification_error_does_not_restore_position_or_pending(self):
        self.notifications.send.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            await self.close(1, 0)
        state = self.reload()
        self.assertIsNone(state.pending_order(SYMBOL))
        self.assertNotIn(SYMBOL, state.snapshot().positions)
