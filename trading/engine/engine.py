"""两市场共用交易时序：观察、反手、持仓判断、下单、确认和结算。"""

import asyncio
import atexit
import time
from contextlib import AsyncExitStack
from dataclasses import replace
from types import MappingProxyType
from uuid import uuid4

from trading.clock import market_time
from trading.domain.order import (
    ActionKind,
    AshareIntent,
    ExecutionResult,
    ExecutionStatus,
    OrderSignal,
    TradeIntent,
)
from trading.domain.state import StatePatch
from trading.engine.scanner import MarketScanner, ScanOutcome
from trading.engine.settlement import settle_fill
from trading.history.projection import capture_signal
from trading.markets.base import InsufficientKlineHistory
from trading.markets.scope import request_scope
from trading.notifications import MARKET_MESSAGES
from trading.version import STRATEGY_VERSION


class TradingEngine:
    CYCLE_TIMEOUT_SECONDS = 55
    DAILY_TIMEOUT_SECONDS = 180
    MAX_CONCURRENT_REQUESTS = 8

    def __init__(self, strategy, executor, state, notifications, http, logger):
        self.strategy, self.executor, self.state = strategy, executor, state
        self.notifications, self.http, self.logger = notifications, http, logger
        self.scanner = MarketScanner(strategy, state, logger)
        self.messages = MARKET_MESSAGES[strategy.MARKET]
        self._cycle_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)

    def initialize(self):
        self.state.load()
        atexit.register(self.state.save)

    async def close(self):
        async with self._cycle_lock:
            try:
                await self.strategy.data.close()
                await self.http.close()
            finally:
                await self.state.history.flush()

    async def run_market_cycle(self, now=None):
        async with self._cycle_lock:
            try:
                now = market_time(now)
                timeout = self.CYCLE_TIMEOUT_SECONDS
                deadline = time.monotonic() + timeout
                await asyncio.wait_for(
                    self.scanner.scan(now, deadline, self.process_instrument), timeout
                )
            except TimeoutError:
                self.logger.info("扫描窗口到期，未完成标的保留待后续扫描")
            except Exception:
                self.logger.exception("扫描失败")
            finally:
                try:
                    self.state.save_position_changes()
                finally:
                    await self.state.history.flush()

    async def process_instrument(self, symbol, context):
        diagnostic_scope = request_scope.set("other")
        try:
            pending = self.state.pending_order(symbol)
            if pending is not None:
                request_scope.set("pending")
                async with self._semaphore:
                    result = await self.executor.reconcile(pending)
                    await self._finish_execution(pending, result, context)
                if result.status == ExecutionStatus.UNKNOWN:
                    return ScanOutcome.PENDING
                return ScanOutcome.PROCESSED

            prior = self.state.snapshot()
            scope = "observed" if symbol in prior.observations else "unobserved"
            request_scope.set("held" if symbol in prior.positions else scope)
            decision = await self.strategy.prepare_instrument(symbol, prior, context)
            self.state.apply(decision.patch)
            if not decision.proceed:
                return ScanOutcome.SKIPPED
            # 等待WS不占用交易/历史请求并发名额，避免慢标的挡住已就绪标的。
            if not await self.strategy.data.wait_ready(symbol):
                return ScanOutcome.NO_DATA
            rules = context.universe_request
            if (
                rules is not None
                and not rules.done()
                and symbol not in prior.positions
                and symbol not in self.strategy.recovery_candidates()
            ):
                await asyncio.shield(rules)
            async with AsyncExitStack() as slot:
                await slot.enter_async_context(self._semaphore)
                return await self._trade_bars(symbol, context, slot)
        except InsufficientKlineHistory as error:
            self.logger.info(str(error))
            return ScanOutcome.SKIPPED
        except Exception:
            self.logger.exception(f"{symbol}处理失败")
            return ScanOutcome.FAILED
        finally:
            request_scope.reset(diagnostic_scope)

    async def _observe(self, symbol, bars, state, context, *, preview):
        try:
            patch = await self.strategy.maintain_observation(
                symbol, bars, state, context
            )
            if preview:
                if not patch.observations:
                    return state, patch
                # 规则返回时行情可能变化，旧报价的观察不能提前覆盖冷却或方向。
                observations = dict(state.observations)
                for code, obs in patch.observations:
                    if obs is None:
                        observations.pop(code, None)
                    else:
                        observations[code] = obs
                return replace(
                    state, observations=MappingProxyType(observations)
                ), patch
            self.state.apply(patch)
            return self.state.snapshot(), patch
        except Exception:
            if symbol not in state.positions:
                raise
            self.logger.exception(f"{symbol}观察维护失败，继续原持仓管理")
            return state, None

    async def _trade_bars(self, symbol, context, slot):
        strategy, store = self.strategy, self.state
        rules = context.universe_request

        async def wait_for_rules():
            if not rules.done():
                await slot.aclose()
                await asyncio.shield(rules)
                await slot.enter_async_context(self._semaphore)

        revision = self.executor.signal_revision
        bars = await strategy.data.fetch_bars(symbol, context)
        if not bars:
            return ScanOutcome.NO_DATA
        waiting = rules is not None and not rules.done()
        state = store.snapshot()
        held = state.positions.get(symbol)
        preview = waiting and (held is not None or symbol in state.pending_holdings)
        view, observed = await self._observe(
            symbol, bars, state, context, preview=preview
        )
        unavailable = observed is None
        reverse = confirmation = None
        resumed = False
        if held is None:
            decision = await strategy.evaluate_signal(symbol, bars, view, context)
            if preview and not decision.patch.positions and observed is not None:
                store.apply(observed)
            store.apply(decision.patch)
            if decision.patch.positions:
                held = store.position(symbol)
            if held is not None:
                store.remember_recovery(symbol, held)
                resumed = symbol in view.pending_holdings
                if resumed:
                    # 已确认余仓，先用原保护检查退出；恢复当轮不能增加敞口。
                    view = replace(view, positions={symbol: held})

        if symbol in state.positions or resumed:
            for _ in range(2):
                if not resumed and not unavailable:
                    try:
                        decision = await strategy.reversal_signal(
                            symbol, bars, view, context
                        )
                        store.apply(decision.patch)
                        confirmation = decision.confirmation
                        unavailable = (
                            confirmation is not None and confirmation.confirmed is None
                        )
                        reverse = decision.intent
                    except Exception:
                        self.logger.exception(
                            f"{symbol}反向信号确认失败，继续原持仓管理"
                        )
                        unavailable = True
                        confirmation = None
                if reverse is not None:
                    break
                decision = await strategy.manage_position(symbol, bars, view, context)
                store.apply(decision.patch)
                action = decision.intent
                if (
                    not waiting
                    or action is None
                    or (action.kind == ActionKind.CLOSE and action.ratio == 1)
                ):
                    break
                await wait_for_rules()
                waiting = False
                latest = await strategy.data.fetch_bars(symbol, context)
                if not latest:
                    return ScanOutcome.NO_DATA
                # 校时只复验原加仓意图，不把重新生效的持仓量读数改判为本轮平仓。
                if latest == bars or (
                    action.kind == ActionKind.ADD
                    and revision != self.executor.signal_revision
                ):
                    break
                bars = latest
                held = store.position(symbol)
                view, observed = await self._observe(
                    symbol,
                    bars,
                    replace(state, positions={symbol: held}),
                    context,
                    preview=True,
                )
                unavailable = observed is None
            if preview and observed is not None and observed.observations:
                store.apply(observed)

        intent = decision.intent
        if reverse is not None:
            intent = TradeIntent(
                ActionKind.CLOSE,
                symbol,
                held.model_copy(update={"close_reason": "反向信号"}),
                bars.price,
                reverse.atr,
            )
        signal = capture_signal(
            store.history,
            strategy.MARKET,
            self.logger,
            symbol,
            bars,
            context,
            held,
            decision.inputs,
            reversal="unavailable" if unavailable else reverse is not None,
            confirmation=confirmation,
            intent=intent,
        )
        if intent is None:
            return ScanOutcome.PROCESSED
        executed = await self.execute_action(
            intent, context, signal=signal, revision=revision
        )
        if store.pending_order(symbol) is not None:
            return ScanOutcome.PENDING
        if reverse is not None and executed and store.position(symbol) is None:
            if waiting:
                await wait_for_rules()
                if not self.executor.quote_still_valid(reverse, signal):
                    return ScanOutcome.PROCESSED
            await self.execute_action(
                reverse, context, signal=signal, revision=revision
            )
            if store.pending_order(symbol) is not None:
                return ScanOutcome.PENDING
        return ScanOutcome.PROCESSED

    def _remove_position(self, intent, context, *, confirmed_flat=False):
        observation = self.strategy.observation_after_close(
            intent, self.state.snapshot(), context.now
        )
        self.state.apply(
            StatePatch(
                positions=() if confirmed_flat else ((intent.symbol, None),),
                observations=((intent.symbol, observation),),
                confirmed_flat=(intent.symbol,) if confirmed_flat else (),
            )
        )

    async def _send_signal(self, intent):
        await self.notifications.send(
            self.messages.signal_message(intent), channel=self.messages.SIGNAL_CHANNEL
        )

    async def execute_action(
        self, intent, context, *, signal=None, revision=None
    ) -> bool:
        state, executor = self.state, self.executor
        symbol = intent.symbol
        opening = intent.kind == ActionKind.OPEN
        closing = intent.kind == ActionKind.CLOSE
        if state.pending_order(symbol) is not None:
            return False
        if not closing and not state.can_increase(symbol):
            return False
        if isinstance(intent, AshareIntent) and not intent.is_current(
            state.position(symbol), context.trading_day
        ):
            return False
        if revision is None:
            revision = executor.signal_revision

        def signal_expired():
            return (
                revision != executor.signal_revision
                and not executor.signal_still_valid(intent, signal)
            )

        if opening and signal_expired():
            return False
        prior = None

        def record_holding(evidence):
            nonlocal prior
            prior = evidence
            if closing and state.pending_holding(symbol) is not None:
                state.apply(StatePatch(verified_held=((symbol, evidence),)))

        live = executor.REQUIRES_ORDER_JOURNAL
        if live and not opening:
            order = await executor.prepare(intent, on_holding=record_holding)
        else:
            order = await executor.prepare(intent)
        if order is None:
            return False
        if not order.no_position:
            if not closing and signal_expired():
                self.logger.warning(f"{symbol}校时后信号失效，取消本次委托")
                return False
            if opening and self.messages.SIGNAL_BEFORE_ORDER:
                await self._send_signal(intent)

        durable = live and not order.no_position
        order = replace(
            order,
            signal=signal
            or OrderSignal(
                signal_time=market_time(context.now), strategy_version=STRATEGY_VERSION
            ),
            client_order_id="at-" + uuid4().hex if durable else order.client_order_id,
        )
        if durable:
            try:
                state.remember_order(order, durable=True)
            except Exception:
                self.logger.exception("真实订单恢复日志保存失败，取消提交")
                return False
        result = await self._submit_once(
            order, context, revision=revision if durable else None, prior=prior
        )
        if durable and result.status == ExecutionStatus.REVALIDATE:
            try:
                retry = await executor.prepare_retry(order, prior)
            except asyncio.CancelledError:
                await self._finish_execution(order, result, context)
                raise
            except (
                ArithmeticError,
                ValueError,
                TypeError,
                LookupError,
                RuntimeError,
                OSError,
            ) as error:
                self.logger.warning(f"{symbol}拒单复验失败:{type(error).__name__}")
                retry = None
            if state.pending_order(symbol) is not order:
                return False
            if retry is None:
                self.logger.warning(f"{symbol}复验条件不满足，放弃重试")
            elif retry.no_position:
                result = ExecutionResult(
                    ExecutionStatus.NO_POSITION, remaining_quantity=0
                )
            elif closing or state.can_increase(symbol):
                result = await self._submit_once(
                    order, context, revision=revision, prior=prior, retry=True
                )
        return await self._finish_execution(order, result, context)

    async def _submit_once(self, order, context, *, revision, prior, retry=False):
        if revision is None:
            submission = self.executor.submit(order)
        else:
            submission = self.executor.submit_checked(
                order,
                prior,
                revision=revision,
                retry=retry,
                cancelled=asyncio.current_task().cancelling,
            )
        submitting = asyncio.create_task(submission)
        try:
            return await asyncio.shield(submitting)
        except asyncio.CancelledError:
            try:
                result = await submitting
                await self._finish_execution(order, result, context)
            finally:
                raise

    async def _finish_execution(self, order, result, context, *, notify=True):
        intent = order.intent
        symbol, kind = intent.symbol, intent.kind
        status = result.status
        if status == ExecutionStatus.UNKNOWN:
            return False
        live = self.executor.REQUIRES_ORDER_JOURNAL
        durable = live and self.state.pending_order(symbol) is not None
        if not result.filled:
            flat = status in (ExecutionStatus.ABSENT, ExecutionStatus.NO_POSITION)
            if status == ExecutionStatus.ABSENT:
                # 查无原单本身不是成交，只有之前已确认的平仓需要结清冷却。
                waiting = self.state.pending_holding(symbol)
                if (
                    waiting is not None
                    and waiting.action == "CLOSE"
                    and waiting.position.position_id == intent.position.position_id
                ):
                    self._remove_position(intent, context, confirmed_flat=True)
            elif status == ExecutionStatus.NO_POSITION:
                standalone = live and not durable
                self._remove_position(intent, context, confirmed_flat=standalone)
                if standalone:
                    return False
            self.state.resolve_order(
                symbol, durable=durable, clear_position=flat, unfilled=not flat
            )
            return False

        if order.receipt:
            confirmed_time = order.receipt.confirmed_time
        else:
            confirmed_time = market_time()
            if durable and kind != ActionKind.OPEN and not order.confirmed_trade:
                self.state.record_receipt(order, result, confirmed_time)
        try:
            result = await self.executor.complete_result(order, result)
        finally:
            # 余仓补查被取消或失败也必须提交已确认成交，不能据此反手。
            position, settled_result = settle_fill(
                self.strategy,
                self.state,
                self.logger,
                order,
                result,
                context,
                confirmed_time.isoformat(),
                durable=durable,
            )
        if not notify:
            return True
        if kind == ActionKind.OPEN and not self.messages.SIGNAL_BEFORE_ORDER:
            await self._send_signal(intent)
        message = self.messages.trade_message(order, settled_result, position)
        if message:
            await self.notifications.send(message, channel="pushplus")
        if durable and kind == ActionKind.CLOSE:
            return result.fully_executed and result.remaining_quantity == 0
        return True

    async def push_daily_report(self, now=None):
        async with self._cycle_lock:
            now = market_time(now)
            strategy, state = self.strategy, self.state
            timeout = self.DAILY_TIMEOUT_SECONDS
            try:
                if not await strategy.daily_report_due(now):
                    return
                try:
                    try:
                        report = await asyncio.wait_for(
                            self.messages.build_daily_report(
                                strategy.data, now, state.snapshot()
                            ),
                            timeout,
                        )
                        await asyncio.wait_for(
                            self.notifications.send(report, channel="pushplus"),
                            self.http.timeout,
                        )
                    except Exception:
                        self.logger.exception("每日报告失败")
                    try:
                        changed, patch = await asyncio.wait_for(
                            strategy.refresh_universe(now, state.snapshot()), timeout
                        )
                        state.apply(patch)
                        if changed:
                            self.scanner.window_id = None
                    except Exception:
                        self.logger.exception("标的池刷新失败")
                finally:
                    try:
                        state.save()
                    except Exception:
                        self.logger.exception("保存失败，保留旧文件")
            finally:
                await state.history.flush()
