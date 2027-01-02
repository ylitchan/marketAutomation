import asyncio
import concurrent.futures
import datetime
import tempfile
import threading
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import requests
from binance_common.configuration import ConfigurationRestAPI
from binance_common.errors import BadRequestError
from binance_sdk_derivatives_trading_portfolio_margin.derivatives_trading_portfolio_margin import (
    DerivativesTradingPortfolioMargin,
)

from trading.domain.market import AccountPositions
from trading.domain.order import (
    ActionKind,
    ExecutionResult,
    ExecutionStatus,
    PreparedOrder,
    TradeIntent,
)
from trading.domain.position import OIStop, Position, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.engine.engine import TradingEngine
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext
from trading.markets.binance.data import BinanceMarketData
from trading.markets.binance.executor import BinanceExecutor
from trading.markets.binance.gateway import BinanceGateway
from trading.state.state import TradingState
from trading.strategy.autobn.strategy import AUTOBN

SYMBOL = "TESTUSDT"
NOW = datetime.datetime(2026, 12, 15, tzinfo=datetime.UTC)


def missing():
    return BadRequestError("Order does not exist", -2013)


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        self.path.write_text("{}")
        self.state = self.reload()
        self.api = Mock(_session=requests.Session())
        self.addCleanup(self.api._session.close)
        self.gateway = BinanceGateway(
            market_client=Mock(), papi_client=Mock(rest_api=self.api)
        )
        self.gateway.clock.sync = AsyncMock(return_value=True)
        self.api.query_um_order = Mock(side_effect=missing())
        self.api.query_all_current_um_open_orders = Mock(return_value=[])
        self.api.query_all_current_um_open_algo_orders = Mock(return_value=[])
        self.api.query_um_position_information = Mock(return_value=[])
        self.gateway.call = AsyncMock(side_effect=lambda fn, **kw: fn(**kw))
        self.data = BinanceMarketData(self.gateway, Mock())
        self.executor = BinanceExecutor(self.gateway, self.data, Mock())
        self.notifications = Mock(send=AsyncMock())
        self.engine = TradingEngine(
            AUTOBN(self.data),
            self.executor,
            self.state,
            self.notifications,
            Mock(),
            Mock(),
        )
        self.held = Position(
            take_profit=110,
            stop_loss=90,
            position_side=PositionSide.LONG,
            entry_price=100,
            name=SYMBOL,
            date=20261201,
            strategy=(StrategyTag.BZ,),
            tp_count=3,
            guard=OIStop(open_interest=100),
        )
        self.state.apply(StatePatch(positions=((SYMBOL, self.held),)))
        self.order = PreparedOrder(
            TradeIntent(ActionKind.ADD, SYMBOL, self.held, 90),
            1,
            90,
            100,
            client_order_id="at-test",
        )
        self.context = MarketContext(now=NOW)

    def reload(self):
        state = TradingState("AUTOBN", self.path)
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
            (PositionSide.LONG, 90, 110),
            (PositionSide.SHORT, 110, 90),
        ):
            held = self.held.model_copy(
                update={"position_side": side, "stop_loss": stop, "take_profit": target}
            )
            for kind in (ActionKind.OPEN, ActionKind.ADD):
                self.gateway.positions = AsyncMock(
                    return_value=[]
                    if kind == ActionKind.OPEN
                    else [
                        {
                            "symbol": SYMBOL,
                            "positionSide": side.value,
                            "entryPrice": "100",
                        }
                    ]
                )
                price = 98 if side == PositionSide.LONG else 102
                intent = TradeIntent(kind, SYMBOL, held, price, 1)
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
        self.state.apply(StatePatch(positions=((SYMBOL, held),)))
        intent = TradeIntent(ActionKind.CLOSE, SYMBOL, held, 110, 2, 0.7, "first")
        order = replace(self.order, intent=intent)
        self.state.remember_order(order, durable=True)
        self.state.save()
        restored = self.reload()
        self.assertEqual(
            restored.pending_order(SYMBOL).intent.position.stop_atr_sign, 1
        )
        self.assertEqual(restored.snapshot().positions[SYMBOL].stop_atr_sign, 1)
        for status in (ExecutionStatus.UNKNOWN, ExecutionStatus.FAILED):
            await self.engine._finish_execution(
                order, ExecutionResult(status), self.context
            )
            self.assertEqual(self.state.snapshot().positions[SYMBOL], held)
        self.held = held
        await self.close(0.7, 1, "first")
        after = self.reload().snapshot().positions[SYMBOL]
        self.assertEqual(
            (after.stop_loss, after.stop_atr_sign, after.tp_count), (105, 1, 1)
        )

    async def test_missing_twice_no_orders_no_position_resolves_across_restart(self):
        self.state.remember_order(self.order, durable=True)
        self.state.save()
        self.assertEqual(await self.scan(), ScanOutcome.PENDING)
        self.api.query_all_current_um_open_orders.assert_not_called()
        self.assertEqual(await self.scan(), ScanOutcome.PROCESSED)
        self.api.query_all_current_um_open_orders.assert_called_once_with(
            symbol=SYMBOL, recv_window=60000
        )
        self.api.query_um_position_information.assert_called_once()
        for state in (self.state, self.reload()):
            self.assertIsNone(state.pending_order(SYMBOL))
            self.assertNotIn(SYMBOL, state.snapshot().positions)
        self.notifications.send.assert_not_awaited()
        self.assertFalse(self.state.history.unwritten)
        self.api.new_um_order.assert_not_called()

    async def test_unreliable_position_rows_are_not_zero_exposure(self):
        for amount, symbol, side in (
            (None, SYMBOL, "LONG"),
            (False, SYMBOL, "LONG"),
            ("", SYMBOL, "LONG"),
            ("nan", SYMBOL, "LONG"),
            ("-Infinity", SYMBOL, "LONG"),
            ("1", "OTHER", "LONG"),
            ("2", SYMBOL, "INVALID"),
        ):
            with self.subTest(amount=amount, symbol=symbol, side=side):
                self.api.query_um_position_information.return_value = [
                    {"symbol": symbol, "positionSide": side, "positionAmt": amount}
                ]
                self.assertIsNone(await self.gateway.position_amount(SYMBOL, "LONG"))
        self.api.query_um_position_information.return_value = [
            {"symbol": SYMBOL, "positionSide": "LONG", "positionAmt": "0"}
        ]
        self.assertEqual(await self.gateway.position_amount(SYMBOL, "LONG"), (0, 0))

    async def test_invalid_cost_keeps_valid_exposure_and_existing_entry(self):
        for entry in (True, "Infinity", "NaN", "invalid", None, "-4"):
            with self.subTest(entry=entry):
                row = {
                    "symbol": SYMBOL,
                    "positionSide": "LONG",
                    "positionAmt": "2",
                    "entryPrice": entry,
                }
                self.api.query_um_position_information.return_value = [row]
                self.assertEqual(
                    await self.gateway.position_amount(SYMBOL, "LONG"), (2, 0)
                )
                self.state.apply(
                    self.engine.strategy.positions_patch(
                        AccountPositions((row,)), self.state.snapshot(), NOW
                    )
                )
                self.assertEqual(self.state.snapshot().positions[SYMBOL], self.held)

    async def test_invalid_executed_amount_does_not_decide_expired_fill(self):
        for qty in (True, "-1", "NaN", "Infinity", "bad", None, ""):
            with self.subTest(qty=qty):
                result = self.executor._response_result(
                    self.order, {"status": "EXPIRED", "executedQty": qty}
                )
                self.assertEqual(result.status, ExecutionStatus.UNKNOWN)
        for qty, status in (
            ("0", ExecutionStatus.FAILED),
            ("0.3", ExecutionStatus.FILLED),
        ):
            with self.subTest(qty=qty):
                result = self.executor._response_result(
                    self.order, {"status": "CANCELED", "executedQty": qty}
                )
                self.assertEqual(result.status, status)

    async def test_invalid_optional_quantity_preserves_filled_status_and_strategy_amount(
        self,
    ):
        order = replace(self.order, quantity=2)
        for qty in (True, "-1", "NaN", "Infinity", "bad", None, "0"):
            with self.subTest(qty=qty):
                result = self.executor._response_result(
                    order, {"status": "FILLED", "executedQty": qty}
                )
                self.assertTrue(result.filled)
                self.assertIsNone(result.executed_quantity)
                self.assertEqual(result.quantity, order.quantity)

    async def test_metadata_retry_scans_recovered_slot_without_rechecking_account(self):
        self.state.apply(StatePatch(positions=((SYMBOL, None),)))
        info = self.gateway.market_client.rest_api.exchange_information
        contracts = [
            {
                "symbol": f"S{i}USDT",
                "status": "TRADING",
                "quoteAsset": "USDT",
                "quantityPrecision": 2,
            }
            for i in reversed(range(10))
        ]
        info.side_effect = [TimeoutError(), {"symbols": contracts}]
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        process = AsyncMock(return_value=ScanOutcome.PROCESSED)
        for minute in range(3):
            await self.engine.scanner.scan(
                NOW + datetime.timedelta(minutes=minute), 1, process
            )
            if minute == 0:
                process.assert_not_awaited()
        self.assertEqual(
            [call.args[0] for call in process.await_args_list],
            ["S1USDT", "S6USDT", "S2USDT", "S7USDT"],
        )
        self.assertEqual(info.call_count, 2)
        self.api.query_um_position_information.assert_called_once()

    async def test_empty_universe_retries_through_invalid_and_inactive_contracts(self):
        info = self.gateway.market_client.rest_api.exchange_information
        inactive = {
            "symbol": SYMBOL,
            "quoteAsset": "USDT",
            "status": "BREAK",
            "quantityPrecision": 2,
        }
        info.side_effect = [
            {"symbols": None},
            {"symbols": []},
            {"symbols": [inactive]},
            {"symbols": [inactive | {"status": "TRADING"}]},
        ]
        self.api.query_um_position_information.side_effect = [TimeoutError(), []]
        for minute in range(5):
            now = NOW + datetime.timedelta(minutes=minute)
            _, patch = await self.engine.strategy.prepare_cycle(
                now, self.state.snapshot()
            )
            self.state.apply(patch)
            self.assertEqual(SYMBOL in self.state.snapshot().positions, minute == 0)
            self.assertEqual(self.data.universe(), () if minute < 3 else (SYMBOL,))
            if minute == 2:
                self.assertEqual(self.data.precision(SYMBOL), Decimal("0.01"))
        self.assertEqual(info.call_count, 4)
        self.assertEqual(self.api.query_um_position_information.call_count, 2)

    async def test_daily_metadata_failure_keeps_pool_and_retries_only_failed_account(
        self,
    ):
        info = self.gateway.market_client.rest_api.exchange_information
        contract = {
            "symbol": SYMBOL,
            "status": "TRADING",
            "quoteAsset": "USDT",
            "quantityPrecision": 2,
        }
        info.side_effect = [{"symbols": [contract]}, TimeoutError()]
        self.api.query_um_position_information.side_effect = [[], TimeoutError(), []]
        self.assertTrue(await self.data.bootstrap(NOW))
        daily = NOW + datetime.timedelta(days=1)
        self.assertFalse(await self.data.refresh(daily))
        for minute in (1, 2):
            await self.data.bootstrap(daily + datetime.timedelta(minutes=minute))
        self.assertEqual(self.data.universe(), (SYMBOL,))
        self.assertEqual(self.data.precision(SYMBOL), Decimal("0.01"))
        self.assertEqual(info.call_count, 2)
        self.assertEqual(self.api.query_um_position_information.call_count, 3)

    async def test_slow_metadata_retry_does_not_block_original_order_check(self):
        self.state.remember_order(self.order, durable=True)
        info = self.gateway.market_client.rest_api.exchange_information
        info.side_effect = TimeoutError()
        await self.engine.run_market_cycle(NOW)
        self.assertIsNotNone(self.state.pending_order(SYMBOL))
        self.api.query_um_order.assert_called_once()
        release = asyncio.Event()
        slow = asyncio.Event()
        verified = asyncio.Event()

        async def pending_first(fn, **kwargs):
            if fn is info:
                slow.set()
                await release.wait()
                raise TimeoutError
            result = fn(**kwargs)
            if (
                fn is self.api.query_um_position_information
                and kwargs.get("symbol") == SYMBOL
            ):
                verified.set()
            return result

        self.gateway.call.side_effect = pending_first
        cycle = asyncio.create_task(
            self.engine.run_market_cycle(NOW + datetime.timedelta(minutes=1))
        )
        try:
            await asyncio.wait_for(slow.wait(), 2)
            await asyncio.wait_for(verified.wait(), 2)
        finally:
            release.set()
            await cycle
        self.assertIsNone(self.reload().pending_order(SYMBOL))
        self.api.query_all_current_um_open_orders.assert_called_once()
        self.api.query_all_current_um_open_algo_orders.assert_called_once()
        self.assertEqual(self.api.query_um_order.call_count, 2)
        self.api.new_um_order.assert_not_called()
        self.notifications.send.assert_not_awaited()

    async def test_metadata_retry_leaves_gateway_capacity_for_pending_orders(self):
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.engine.MAX_CONCURRENT_REQUESTS
        )
        asyncio.get_running_loop().set_default_executor(pool)
        self.addCleanup(pool.shutdown)
        del self.gateway.call
        self.addAsyncCleanup(self.data.close)
        self.gateway.diagnostics.report = Mock()
        self.state.apply(StatePatch(positions=((SYMBOL, None),)))
        symbols = [f"S{i}" for i in range(self.engine.MAX_CONCURRENT_REQUESTS)]
        for code in symbols:
            intent = replace(self.order.intent, symbol=code)
            self.state.remember_order(
                replace(self.order, intent=intent, client_order_id=f"at-{code}")
            )
        info = self.gateway.market_client.rest_api.exchange_information
        info.side_effect = TimeoutError()
        self.api.query_um_position_information.return_value = [
            {"symbol": "OTHER", "positionSide": "LONG", "positionAmt": "invalid"}
        ]
        await self.engine.run_market_cycle(NOW)
        release = threading.Event()
        seen = set()
        loop = asyncio.get_running_loop()
        all_started = asyncio.Event()

        def started(symbol):
            seen.add(symbol)
            if len(seen) == len(symbols):
                all_started.set()

        def wait_info():
            release.wait(5)
            raise TimeoutError

        def wait_query(symbol, **kwargs):
            loop.call_soon_threadsafe(started, symbol)
            release.wait(5)
            return {"status": "NEW"}

        info.side_effect = wait_info
        self.api.query_um_order.side_effect = wait_query
        cycle = asyncio.create_task(
            self.engine.run_market_cycle(NOW + datetime.timedelta(minutes=1))
        )
        try:
            await asyncio.wait_for(all_started.wait(), 2)
        finally:
            release.set()
            await cycle
        self.assertCountEqual(seen, symbols)
        self.assertEqual(info.call_count, 2)
        self.assertCountEqual(self.state.pending_symbols(), symbols)
        self.api.new_um_order.assert_not_called()

    async def test_held_symbol_processed_before_slow_pool_retry_and_not_rescanned(self):
        info = self.gateway.market_client.rest_api.exchange_information
        self.api.query_um_position_information.return_value = [
            {
                "symbol": SYMBOL,
                "positionSide": "LONG",
                "positionAmt": "1",
                "entryPrice": "100",
            }
        ]
        info.side_effect = TimeoutError()
        await self.engine.strategy.prepare_cycle(NOW, self.state.snapshot())
        started = asyncio.Event()
        release = asyncio.Event()
        managed = asyncio.Event()
        subscribed = asyncio.Event()
        observed = []

        async def slow(fn, **kwargs):
            if fn is info:
                started.set()
                await release.wait()
                return {
                    "symbols": [
                        {
                            "symbol": code,
                            "status": "TRADING",
                            "quoteAsset": "USDT",
                            "quantityPrecision": 2,
                        }
                        for code in ("AAA", SYMBOL, "Z1", "Z2", "Z3", "Z4", "Z5")
                    ]
                }
            return fn(**kwargs)

        async def process(symbol, context):
            observed.append(symbol)
            if symbol == SYMBOL:
                await asyncio.wait_for(subscribed.wait(), 3)
                managed.set()
            return ScanOutcome.PROCESSED

        self.gateway.call.side_effect = slow
        stream = Mock(
            disconnected=asyncio.Event(),
            open=AsyncMock(),
            subscribe_batch=AsyncMock(),
            unsubscribe_batch=AsyncMock(),
            finish=AsyncMock(),
        )
        stream.subscribe_batch.side_effect = lambda symbols: subscribed.set()
        self.enterContext(
            patch(
                "trading.markets.binance.data.BinanceKlineStream", return_value=stream
            )
        )
        self.addAsyncCleanup(self.data.close)
        cycle = asyncio.create_task(
            self.engine.scanner.scan(NOW + datetime.timedelta(minutes=1), 1, process)
        )
        try:
            await asyncio.wait_for(started.wait(), 2)
            await asyncio.wait_for(managed.wait(), 2)
        finally:
            release.set()
            await cycle
        self.assertEqual(observed, [SYMBOL, "Z5"])
        self.assertEqual(
            [call.args[0] for call in stream.subscribe_batch.await_args_list],
            [[SYMBOL], ["Z5"]],
        )
        self.api.query_um_position_information.assert_called_once()

    async def test_partial_profit_waits_for_grid_without_blocking_a_stop(self):
        from tests.fixtures.history import bars

        profits = [f"A{i}" for i in range(self.engine.MAX_CONCURRENT_REQUESTS)]
        symbols = [*profits, SYMBOL]
        self.state.apply(
            StatePatch(
                positions=tuple(
                    (
                        code,
                        self.held.model_copy(
                            update={"name": code, "position_id": code, "tp_count": 0}
                        ),
                    )
                    for code in symbols
                )
            )
        )
        self.api.query_um_position_information.return_value = [
            {
                "symbol": code,
                "positionSide": "LONG",
                "positionAmt": "0.55",
                "entryPrice": "100",
            }
            for code in symbols
        ]
        self.data.begin_slot = AsyncMock(
            side_effect=lambda names, deadline: sorted(names)
        )
        self.data.wait_ready = AsyncMock(return_value=True)
        self.data.fetch_bars = AsyncMock(
            side_effect=lambda code, _: bars(84 if code == SYMBOL else 116)
        )
        self.gateway.position_amount = AsyncMock(return_value=(0.55, 100))
        stopped = asyncio.Event()
        rules = asyncio.Event()
        sent = []

        async def submit(order, *args, **kwargs):
            sent.append((order.intent.symbol, order.quantity))
            if order.intent.symbol == SYMBOL:
                stopped.set()
            return ExecutionResult(ExecutionStatus.FAILED)

        async def fetch(method, **kwargs):
            if method is self.gateway.market_client.rest_api.exchange_information:
                await rules.wait()
                return {
                    "symbols": [
                        {
                            "symbol": code,
                            "status": "TRADING",
                            "quoteAsset": "USDT",
                            "quantityPrecision": 2,
                            "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.05"}],
                        }
                        for code in symbols
                    ]
                }
            return method(**kwargs)

        self.gateway.call.side_effect = fetch
        self.executor.submit_checked = AsyncMock(side_effect=submit)
        cycle = asyncio.create_task(self.engine.run_market_cycle(NOW))
        try:
            await asyncio.wait_for(stopped.wait(), 2)
            self.assertEqual(sent, [(SYMBOL, 0.55)])
        finally:
            rules.set()
            await cycle
        self.assertCountEqual(sent[1:], [(code, 0.35) for code in profits])
        self.assertFalse(self.state.pending_symbols())
        self.api.new_um_order.assert_not_called()

    async def test_late_rules_do_not_submit_a_profit_after_price_falls(self):
        from tests.fixtures.history import bars

        self.state.apply(
            StatePatch(
                positions=((SYMBOL, self.held.model_copy(update={"tp_count": 0})),)
            )
        )
        self.api.query_um_position_information.return_value = [
            {
                "symbol": SYMBOL,
                "positionSide": "LONG",
                "positionAmt": "0.55",
                "entryPrice": "100",
            }
        ]
        self.data.begin_slot = AsyncMock(side_effect=lambda names, deadline: names)
        self.data.wait_ready = AsyncMock(return_value=True)
        self.data.fetch_bars = AsyncMock(side_effect=[bars(116, 12), bars(84, 13)])
        self.executor.submit_checked = AsyncMock(
            return_value=ExecutionResult(ExecutionStatus.FAILED)
        )
        quote_used = asyncio.Event()
        manage = self.engine.strategy.manage_position

        async def evaluate(*args):
            result = await manage(*args)
            quote_used.set()
            return result

        async def fetch(method, **kwargs):
            if method is self.gateway.market_client.rest_api.exchange_information:
                await quote_used.wait()
                return {
                    "symbols": [
                        {
                            "symbol": SYMBOL,
                            "status": "TRADING",
                            "quoteAsset": "USDT",
                            "quantityPrecision": 2,
                        }
                    ]
                }
            return method(**kwargs)

        self.engine.strategy.manage_position = evaluate
        self.gateway.call.side_effect = fetch
        self.state.history.enqueue_check = Mock()
        self.state.apply = Mock(wraps=self.state.apply)
        await asyncio.wait_for(self.engine.run_market_cycle(NOW), 3)
        self.assertNotIn(SYMBOL, self.state.snapshot().observations)
        self.assertFalse(
            any(call.args[0].observations for call in self.state.apply.call_args_list)
        )
        self.state.history.enqueue_check.assert_called_once()
        self.assertEqual(
            self.state.history.enqueue_check.call_args.args[0]["price"], 84
        )
        self.executor.submit_checked.assert_awaited_once()
        order = self.executor.submit_checked.await_args.args[0]
        self.assertEqual((order.intent.price, order.quantity), (84, 0.55))
        self.assertIsNone(order.intent.take_profit_stage)
        self.api.new_um_order.assert_not_called()

    async def test_rule_wait_does_not_loosen_tightened_profit_stop(self):
        from tests.fixtures.history import bars

        self.api.query_um_position_information.return_value = [
            {
                "symbol": SYMBOL,
                "positionSide": "LONG",
                "positionAmt": "0.55",
                "entryPrice": "100",
            }
        ]
        self.data.begin_slot = AsyncMock(side_effect=lambda names, deadline: names)
        self.data.wait_ready = AsyncMock(return_value=True)
        self.data.fetch_bars = AsyncMock(side_effect=[bars(116), bars(104)])
        self.data.oi_5m = AsyncMock(return_value=[{"sumOpenInterest": 150}])
        self.data.oi_history = AsyncMock(return_value=[])
        self.executor.submit_checked = AsyncMock(
            return_value=ExecutionResult(ExecutionStatus.FAILED)
        )
        priced = asyncio.Event()
        manage = self.engine.strategy.manage_position

        async def evaluate(*args):
            result = await manage(*args)
            priced.set()
            return result

        async def delayed(method, **kwargs):
            if method is self.gateway.market_client.rest_api.exchange_information:
                await priced.wait()
                raise TimeoutError
            return method(**kwargs)

        self.engine.strategy.manage_position = evaluate
        self.gateway.call.side_effect = delayed
        await asyncio.wait_for(self.engine.run_market_cycle(NOW), 3)
        self.assertEqual(self.state.position(SYMBOL).stop_loss, 108)
        self.executor.submit_checked.assert_awaited_once()
        order = self.executor.submit_checked.await_args.args[0]
        self.assertEqual((order.intent.price, order.quantity), (104, 0.55))
        self.assertIsNone(order.intent.take_profit_stage)
        self.api.new_um_order.assert_not_called()

    async def test_empty_pool_still_processes_holding_recovery_and_pending_order(self):
        self.state.remember_order(self.order)
        self.state.apply(
            StatePatch(
                positions=(("HELD", self.held.model_copy(update={"name": "HELD"})),)
            )
        )
        positions = [
            {
                "symbol": name,
                "positionSide": "LONG",
                "positionAmt": "1",
                "entryPrice": "100",
            }
            for name in (SYMBOL, "HELD", "RECOVER")
        ]
        self.api.query_um_position_information.return_value = positions
        info = self.gateway.market_client.rest_api.exchange_information
        info.side_effect = TimeoutError()
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        for minute in range(2):
            process = AsyncMock(return_value=ScanOutcome.PROCESSED)
            await self.engine.scanner.scan(
                NOW + datetime.timedelta(minutes=minute), 1, process
            )
            self.assertCountEqual(
                self.data.begin_slot.await_args.args[0], ["HELD", "RECOVER"]
            )
            self.assertCountEqual(
                [call.args[0] for call in process.await_args_list],
                [SYMBOL, "HELD", "RECOVER"],
            )
        self.assertEqual(info.call_count, 2)
        self.api.query_um_position_information.assert_called_once()

    async def test_unrelated_bad_account_row_does_not_block_known_recovery(self):
        other = {
            "symbol": "OTHER",
            "positionSide": "SHORT",
            "positionAmt": "-1",
            "entryPrice": "105",
        }
        bad = {"symbol": SYMBOL, "positionSide": "LONG", "positionAmt": ""}
        self.api.query_um_position_information.return_value = [bad, other]
        self.gateway.market_client.rest_api.exchange_information.return_value = {
            "symbols": []
        }
        strategy = self.engine.strategy
        _, changes = await strategy.prepare_cycle(NOW, self.state.snapshot())
        self.state.apply(changes)
        self.assertIn("OTHER", self.data.recovery_symbols())
        self.assertIn(SYMBOL, self.state.snapshot().positions)
        with self.assertRaises((ValueError, ArithmeticError)):
            await self.gateway.positions()
        self.api.query_um_position_information.return_value = [other]
        _, changes = await strategy.prepare_cycle(
            NOW + datetime.timedelta(minutes=1), self.state.snapshot()
        )
        self.state.apply(changes)
        self.assertNotIn(SYMBOL, self.state.snapshot().positions)
        self.assertIn("OTHER", self.data.recovery_symbols())
        self.assertEqual(
            self.gateway.market_client.rest_api.exchange_information.call_count, 2
        )

    async def test_failed_bootstrap_account_retries_only_positions_then_stops(self):
        row = {
            "symbol": "OTHER",
            "positionSide": "SHORT",
            "positionAmt": "-2",
            "entryPrice": "102",
        }
        self.api.query_um_position_information.side_effect = [TimeoutError(), [row]]
        info = self.gateway.market_client.rest_api.exchange_information
        info.return_value = {
            "symbols": [
                {
                    "symbol": "OTHER",
                    "quoteAsset": "USDT",
                    "status": "TRADING",
                    "quotePrecision": 3,
                    "quantityPrecision": 2,
                }
            ]
        }
        for minute in range(3):
            _, update = await self.engine.strategy.prepare_cycle(
                NOW + datetime.timedelta(minutes=minute), self.state.snapshot()
            )
            self.state.apply(update)
            if minute == 0:
                self.assertIn(SYMBOL, self.state.snapshot().positions)
        self.assertEqual(self.api.query_um_position_information.call_count, 2)
        self.assertNotIn(SYMBOL, self.state.snapshot().positions)
        self.assertIn("OTHER", self.data.recovery_symbols())
        info.assert_called_once()

    async def test_add_checks_latest_cost_before_any_other_order_action(self):
        self.data.precision = Mock(return_value=Decimal("0.001"))
        self.gateway.account = AsyncMock(
            return_value={"available": 1000, "equity": 1000, "maintenance": 1}
        )
        self.gateway.submit = AsyncMock(return_value={"status": "REJECTED"})
        mark = self.gateway.market_client.rest_api.mark_price
        leverage = self.api.change_um_initial_leverage
        leverage.return_value = {"leverage": 5}
        for side, entry, price, stop, target, step in (
            (PositionSide.SHORT, 105, 110.5, 125, 75, 1),
            (PositionSide.LONG, 95, 89.5, 75, 125, -1),
        ):
            held = self.held.model_copy(
                update={"position_side": side, "stop_loss": stop, "take_profit": target}
            )
            self.state.apply(StatePatch(positions=((SYMBOL, held),)))
            intent = TradeIntent(ActionKind.ADD, SYMBOL, held, price, 10)
            row = {
                "symbol": SYMBOL,
                "positionSide": side.value,
                "positionAmt": str(-step),
            }
            mark.return_value = {"markPrice": price}
            boundary = entry + step * intent.atr
            for cost, trigger in (
                (entry, price),
                (entry, boundary),
                (None, price),
                (0, price),
                (True, price),
                ("NaN", price),
                ("Infinity", price),
            ):
                with self.subTest(side=side, cost=cost, trigger=trigger):
                    self.api.query_um_position_information.return_value = [
                        row | {"entryPrice": cost}
                    ]
                    self.gateway.account.reset_mock()
                    mark.reset_mock()
                    leverage.reset_mock()
                    self.assertFalse(
                        await self.engine.execute_action(
                            replace(intent, price=trigger), self.context
                        )
                    )
                    self.gateway.account.assert_not_awaited()
                    mark.assert_not_called()
                    leverage.assert_not_called()
                    self.gateway.submit.assert_not_awaited()
                    self.assertFalse(self.state.pending_symbols())
                    self.assertFalse(Path(self.state.journal.filename).exists())
            self.api.query_um_position_information.return_value = [
                row | {"entryPrice": str(entry)}
            ]
            self.api.query_um_position_information.reset_mock()
            leverage.reset_mock()
            order = await self.executor.prepare(
                replace(intent, price=boundary + step * 0.01)
            )
            self.assertIsNotNone(order)
            self.api.query_um_position_information.assert_called_once()
            leverage.assert_called_once()

    async def test_add_requires_valid_atr_and_price_before_funding_or_leverage(self):
        self.data.precision = Mock(return_value=Decimal("0.01"))
        self.gateway.positions = AsyncMock(
            return_value=[
                {"symbol": SYMBOL, "positionSide": "LONG", "entryPrice": "100"}
            ]
        )
        self.gateway.account = AsyncMock(
            return_value={"available": 1000, "equity": 1000, "maintenance": 0}
        )
        self.gateway.market_client.rest_api.mark_price.return_value = {
            "markPrice": "95"
        }
        self.api.change_um_initial_leverage.return_value = {"leverage": 5}
        for price, atr in (
            (95, 0),
            (95, -1),
            (95, True),
            (0, 1),
            (False, 1),
            (95, float("nan")),
        ):
            with self.subTest(price=price, atr=atr):
                self.gateway.account.reset_mock()
                self.api.change_um_initial_leverage.reset_mock()
                intent = TradeIntent(ActionKind.ADD, SYMBOL, self.held, price, atr)
                self.assertIsNone(await self.executor.prepare(intent))
                self.gateway.account.assert_not_awaited()
                self.api.change_um_initial_leverage.assert_not_called()

    async def test_add_rechecks_opposite_direction_before_changing_leverage(self):
        row = {
            "symbol": SYMBOL,
            "positionSide": "LONG",
            "positionAmt": "2",
            "entryPrice": "100",
        }
        self.api.query_um_position_information.return_value = [
            row,
            row | {"positionSide": "SHORT", "positionAmt": "-1"},
        ]
        self.data.precision = Mock(return_value=Decimal("0.001"))
        self.gateway.account = AsyncMock(
            return_value={"available": 1000, "equity": 1000, "maintenance": 1}
        )
        self.gateway.market_client.rest_api.mark_price.return_value = {
            "markPrice": "100"
        }
        self.api.change_um_initial_leverage.return_value = {"leverage": 5}
        self.assertIsNone(
            await self.executor.prepare(
                TradeIntent(ActionKind.ADD, SYMBOL, self.held, 100, 1)
            )
        )
        self.api.change_um_initial_leverage.assert_not_called()
        self.gateway.account.assert_not_awaited()
        self.assertIn(SYMBOL, self.data.recovery_symbols())
        exit_order = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, SYMBOL, self.held, 90)
        )
        self.assertEqual(exit_order.quantity, 2)

    async def test_mismatched_order_reply_neither_settles_nor_removes_pending(self):
        self.state.remember_order(self.order, durable=True)
        self.api.query_um_order.side_effect = None
        for key, value in [
            ("clientOrderId", "at-other"),
            ("symbol", "OTHER"),
            ("positionSide", "SHORT"),
            ("side", "SELL"),
        ]:
            with self.subTest(field=key):
                self.api.query_um_order.return_value = {
                    "status": "FILLED",
                    "executedQty": "1",
                    key: value,
                }
                self.assertEqual(await self.scan(), ScanOutcome.PENDING)
                self.assertEqual(self.state.pending_order(SYMBOL), self.order)
                self.assertEqual(self.state.snapshot().positions[SYMBOL], self.held)
                self.assertFalse(self.state.history.unwritten)
        self.api.new_um_order.assert_not_called()
        self.api.query_um_position_information.assert_not_called()

    async def test_unidentifiable_row_cannot_clear_arbitrary_local_positions(self):
        other = {
            "symbol": "OTHER",
            "positionSide": "LONG",
            "positionAmt": "2",
            "entryPrice": "100",
        }
        self.api.query_um_position_information.return_value = [
            other,
            {"positionAmt": None},
        ]
        snapshot = await self.gateway.position_snapshot()
        self.state.apply(
            self.engine.strategy.positions_patch(snapshot, self.state.snapshot(), NOW)
        )
        self.assertIn("OTHER", self.data.recovery_symbols())
        self.assertIn(SYMBOL, self.state.snapshot().positions)
        with self.assertRaises(ValueError):
            await self.gateway.positions()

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
                        ExecutionStatus.UNKNOWN,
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
            self.assertEqual(result.status, ExecutionStatus.UNKNOWN)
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
            self.assertEqual(await self.scan(), ScanOutcome.FAILED)
        for state in (self.state, self.reload()):
            self.assertIsNotNone(state.pending_order(SYMBOL))
            self.assertEqual(state.snapshot().positions[SYMBOL], self.held)

    async def test_submit_lookup_and_restart_are_not_prior_scan_evidence(self):
        self.gateway.submit = AsyncMock(return_value={"status": "NEW"})
        self.assertEqual(
            (await self.executor.submit(self.order)).status, ExecutionStatus.UNKNOWN
        )
        await self.executor.reconcile(self.order)
        restarted = BinanceExecutor(self.gateway, self.data, Mock())
        await restarted.reconcile(self.order)
        self.api.query_all_current_um_open_orders.assert_not_called()

    async def test_live_order_resets_evidence(self):
        self.api.query_um_order.side_effect = [missing(), {"status": "NEW"}, missing()]
        for _ in range(3):
            self.assertEqual(
                (await self.executor.reconcile(self.order)).status,
                ExecutionStatus.UNKNOWN,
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
            self.assertEqual(await self.scan(), ScanOutcome.PENDING)
        self.assertEqual(self.api.query_all_current_um_open_orders.call_count, 1)
        self.assertEqual(await self.scan(), ScanOutcome.PROCESSED)
        self.assertIsNone(self.reload().pending_order(SYMBOL))

    async def test_other_error_never_clears_pending(self):
        self.api.query_um_order.side_effect = BadRequestError("-2013", -1021)
        self.state.remember_order(self.order, durable=True)
        for _ in range(2):
            self.assertEqual(await self.scan(), ScanOutcome.PENDING)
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
        intent = TradeIntent(ActionKind.CLOSE, SYMBOL, self.held, 110, 2, 0.7, stage)
        order = replace(self.order, intent=intent, price=110, ratio=ratio)
        self.state.remember_order(order, durable=True)
        result = ExecutionResult(ExecutionStatus.FILLED, 1, 110, 100, ratio, 1)
        self.gateway.position_amount = AsyncMock(return_value=(remaining, 100))
        await self.engine._finish_execution(order, result, self.context)

    async def test_algo_orders_block_resolution(self):
        self.state.remember_order(self.order, durable=True)
        self.api.query_all_current_um_open_algo_orders.return_value = [
            {"symbol": SYMBOL}
        ]
        for _ in range(2):
            self.assertEqual(await self.scan(), ScanOutcome.PENDING)
        self.api.query_um_position_information.assert_not_called()
        self.api.query_all_current_um_open_algo_orders.assert_called_once_with(
            symbol=SYMBOL, recv_window=60000
        )

    async def test_sdk_requires_successful_array_before_conversion(self):
        api = DerivativesTradingPortfolioMargin(
            config_rest_api=ConfigurationRestAPI(
                api_key="offline", api_secret="offline", retries=0
            )
        )
        gateway = BinanceGateway(market_client=Mock(), papi_client=api)
        gateway.clock.sync = AsyncMock(return_value=True)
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
