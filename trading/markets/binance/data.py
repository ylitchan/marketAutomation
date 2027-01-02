import asyncio
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Literal

from trading.clock import market_time
from trading.domain.market import AccountPositions, MarketBars, OIReading
from trading.domain.numbers import positive_number
from trading.markets.base import InsufficientKlineHistory, MarketData
from trading.markets.binance.records import (
    MarketLimits,
    bar_timestamp_ms,
    binance_bars,
    daily_bar,
    oi_reading,
)
from trading.markets.binance.stream import BinanceKlineStream


def _period_start(stamp: int, interval: int) -> int:
    return stamp // interval * interval


@dataclass
class BinanceCache:
    recovery: dict[str, str | None] = field(default_factory=dict)
    universe: tuple[str, ...] = ()
    symbols_info: dict = field(default_factory=dict)
    lsr_1h: dict = field(default_factory=dict)
    lsr_5m: dict = field(default_factory=dict)
    oi_history: dict = field(default_factory=dict)
    oi_5m: dict = field(default_factory=dict)
    basis_rate: dict = field(default_factory=dict)
    retry_positions: bool = False
    positions: AccountPositions | None = None
    positions_at: datetime | None = None
    kline_history: dict = field(default_factory=dict)


class BinanceMarketData(MarketData):
    KLINE_LIMIT = 30
    LONG_SHORT_RATIO_LIMIT = 30
    OI_QUERY_LIMIT = 30
    HOUR_MS = 3_600_000
    FIVE_MIN_PERIOD_MS = 300_000
    BASIS_RATE_CACHE_TTL = 300
    KLINE_INTERVAL_MS = 86_400_000

    def __init__(self, gateway, logger):
        self.gateway, self.logger = gateway, logger
        self.cache = BinanceCache()
        self._stream = None
        self._ws_task = None
        self._closing = False
        self._slot_lock = asyncio.Lock()
        self._slot_symbols = set()
        self._subscribed_at_ns: dict[str, int] = {}
        self._slot_events = {}
        self._latest_klines = {}
        self._slot_deadline = None
        self._cycle_at = None
        self._connection_generation = 0
        self._active_generation = None
        self._disconnect_notifier = None
        self._disconnect_notified = False
        self._reconnect_delay = 1.0
        self._notice_tasks = set()

    def set_disconnect_notifier(self, notifier):
        self._disconnect_notifier = notifier

    async def begin_slot(self, symbols, deadline):
        if self._closing or self._slot_deadline is not None:
            raise RuntimeError("行情批次生命周期冲突")
        self._slot_symbols.update(symbols)
        self._slot_events = {symbol: asyncio.Event() for symbol in self._slot_symbols}
        self._slot_deadline = deadline
        await self._sync_slot()
        return tuple(sorted(self._slot_symbols))

    async def extend_slot(self, symbols):
        if self._closing or self._slot_deadline is None:
            raise RuntimeError("没有活动行情批次")
        for symbol in symbols:
            if symbol not in self._slot_symbols:
                self._slot_symbols.add(symbol)
                self._slot_events[symbol] = asyncio.Event()
        await self._sync_slot()

    async def _sync_slot(self):
        async with self._slot_lock:
            await self._unsubscribe_completed()
            if not self._slot_symbols:
                return
            if self._stream is not None and not self._stream.disconnected.is_set():
                try:
                    await self._subscribe_active()
                except Exception as error:
                    self._connection_failed(error)
        if self._ws_task is None or self._ws_task.done():
            self._ws_task = asyncio.create_task(self._ws_loop())

    async def _subscribe_active(self):
        if self._active_generation is None:
            self._subscribed_at_ns.clear()
        added = self._slot_symbols - self._subscribed_at_ns.keys()
        if added:
            await self._stream.subscribe_batch(sorted(added))
            self._subscribed_at_ns.update(dict.fromkeys(added, time.monotonic_ns()))
            self.logger.info(
                f"WS新增订阅:{len(added)} 保留订阅:{len(self._subscribed_at_ns)}"
            )
        self._active_generation = self._connection_generation

    async def end_slot(self):
        self._slot_events.clear()
        self._slot_deadline = None
        async with self._slot_lock:
            await self._unsubscribe_completed()
        if self._slot_symbols:
            self.logger.info(f"WS继续保留待处理标的:{len(self._slot_symbols)}")

    async def _unsubscribe_completed(self):
        completed = sorted(self._subscribed_at_ns.keys() - self._slot_symbols)
        if completed and self._stream is not None:
            try:
                await self._stream.unsubscribe_batch(completed)
                for symbol in completed:
                    del self._subscribed_at_ns[symbol]
                self.logger.info(
                    f"WS检测结束退订:{len(completed)} 待处理:{len(self._slot_symbols)}"
                )
            except Exception as error:
                self._connection_failed(error)
                await self._stream.finish()

    def complete_slot_symbol(self, symbol):
        self._slot_symbols.discard(symbol)
        self._latest_klines.pop(symbol, None)

    def _connection_failed(self, error):
        self._active_generation = None
        self._latest_klines.clear()
        for event in self._slot_events.values():
            event.clear()
        if self._stream is not None:
            self._stream.disconnected.set()
        reason = type(error).__name__
        self.logger.warning(f"币安K线WS连接异常:{reason}，准备重连")
        if self._closing or self._disconnect_notified:
            return
        self._disconnect_notified = True
        if self._disconnect_notifier is not None:
            task = asyncio.create_task(self._notify_disconnect(reason))
            self._notice_tasks.add(task)
            task.add_done_callback(self._notice_tasks.discard)

    async def _notify_disconnect(self, reason):
        try:
            await asyncio.wait_for(
                self._disconnect_notifier(
                    f"币安K线WS连接异常，正在重连\n原因:{reason}\n时间:{market_time().isoformat()}"
                ),
                10,
            )
        except Exception:
            self.logger.exception("WS断连PushPlus通知失败")

    async def _ws_loop(self):
        while not self._closing:
            try:
                if self._stream is None or self._stream.disconnected.is_set():
                    async with self._slot_lock:
                        if self._stream is not None:
                            await self._stream.finish()
                        self._connection_generation += 1
                        self._stream = BinanceKlineStream(
                            partial(
                                self._handle_ws_message,
                                generation=self._connection_generation,
                            )
                        )
                        await self._stream.open()
                        self._active_generation = None
                        await self._subscribe_active()
                    self.logger.info("币安K线WS连接已建立（官方SDK market）")
                # SDK处理Ping/Pong；仅在接收结束、异常或轮换时恢复连接。
                await self._stream.disconnected.wait()
                raise ConnectionError("WS连接关闭或轮换")
            except Exception as error:
                self._connection_failed(error)
                await asyncio.sleep(
                    random.uniform(self._reconnect_delay * 0.5, self._reconnect_delay)
                )
                self._reconnect_delay = min(self._reconnect_delay * 2, 30)

    async def close(self):
        self._closing = True
        if close := getattr(self.gateway, "close", None):
            close()
        self._active_generation = None
        if self._ws_task is not None:
            self._ws_task.cancel()
            await asyncio.gather(self._ws_task, return_exceptions=True)
            self._ws_task = None
        if self._stream is not None:
            await self._stream.finish()
            self._stream = None
        for task in tuple(self._notice_tasks):
            task.cancel()
        await asyncio.gather(*self._notice_tasks, return_exceptions=True)
        self._notice_tasks.clear()
        self._slot_deadline = None
        self._slot_symbols.clear()
        self._latest_klines.clear()
        self._slot_events.clear()
        self._subscribed_at_ns.clear()

    def _handle_ws_message(self, payload, generation):
        if generation != self._active_generation or self._closing:
            return
        payload = payload.get("data", payload) if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or payload.get("e") != "kline":
            return
        k = payload.get("k")
        symbol = payload.get("s")
        if (
            not isinstance(k, dict)
            or not isinstance(symbol, str)
            or k.get("s") != symbol
            or symbol not in self._subscribed_at_ns
            or symbol not in self._slot_symbols
            or k.get("i") != "1d"
            or k.get("x") is not False
        ):
            return
        try:
            clock = self.gateway.clock
            start = _period_start(clock.now_ms(), self.KLINE_INTERVAL_MS)
            event_ms = payload["E"]
            previous = self._latest_klines.get(symbol)
            if (
                type(event_ms) is not int
                or k.get("T") != start + self.KLINE_INTERVAL_MS - 1
                or self._predates_subscription(symbol, event_ms)
                or (previous is not None and event_ms <= previous[0])
            ):
                return
            row = daily_bar((k["t"], k["o"], k["h"], k["l"], k["c"], k["v"]), start)
        except KeyError, TypeError, ValueError, OverflowError:
            return
        self._latest_klines[symbol] = (event_ms, row)
        self._reconnect_delay = 1.0
        if (event := self._slot_events.get(symbol)) is not None:
            event.set()
        if previous is None:
            self.logger.debug(f"WS首条行情收到 symbol={symbol} open_time={start}")
        if self._disconnect_notified:
            self._disconnect_notified = False
            self.logger.info("币安K线WS行情已恢复")

    def _predates_subscription(self, symbol, stamp):
        # 校时后需用新样本重新换算原来的订阅确认时刻。
        at = self._subscribed_at_ns.get(symbol)
        return at is not None and stamp <= self.gateway.clock.at_ms(at)

    def _latest_bar(self, symbol):
        value = self._latest_klines.get(symbol)
        now = self.gateway.clock.now_ms()
        if (
            value is None
            or self._active_generation is None
            or self._predates_subscription(symbol, value[0])
            or self._slot_deadline is None
            or time.monotonic() >= self._slot_deadline
            or value[1][0] != _period_start(now, self.KLINE_INTERVAL_MS)
        ):
            return None
        return value

    def retry_quote(self, symbol, signal):
        if signal is None or signal.quote_ms is None:
            return None
        current = self._latest_bar(symbol)
        if current is None:
            return None
        event_ms, bar = current
        now = self.gateway.clock.now_ms()
        start = _period_start(now, self.FIVE_MIN_PERIOD_MS)
        if (
            not start <= signal.quote_ms <= event_ms < start + self.FIVE_MIN_PERIOD_MS
            or event_ms > now + 500
            or now - signal.quote_ms >= 55_000
            or self._predates_subscription(symbol, signal.quote_ms)
        ):
            return None
        return tuple(map(float, bar[2:6]))

    def cached_current_oi(self, symbol) -> float | None:
        cached = self.cache.oi_5m.get(symbol)
        if not cached or not self._current_5m(bar_timestamp_ms(cached[-1])):
            return None
        return positive_number(cached[-1].get("sumOpenInterest"))

    def retry_oi_matches(self, symbol, signal):
        reversal = signal.reversal is True
        reading = signal.reversal_oi_5m if reversal else signal.oi_5m
        if not isinstance(reading, OIReading):
            return True
        now = self.gateway.clock.now_ms()
        if reading.time_ms != _period_start(now, self.FIVE_MIN_PERIOD_MS):
            return False
        peak = signal.reversal_oi_1h_peak if reversal else signal.oi_1h_peak
        if isinstance(peak, OIReading) and peak.time_ms != _period_start(
            now, self.HOUR_MS
        ):
            return False
        cached = self.cache.oi_5m.get(symbol)
        return not cached or (
            bar_timestamp_ms(cached[-1]) == reading.time_ms
            and positive_number(cached[-1].get("sumOpenInterest")) == reading.value
        )

    async def wait_ready(self, symbol):
        event = self._slot_events.get(symbol)
        if event is None:
            return False
        try:
            async with asyncio.timeout(max(0, self._slot_deadline - time.monotonic())):
                while self._latest_bar(symbol) is None:
                    event.clear()
                    await event.wait()
            return True
        except TimeoutError:
            self.logger.info(f"WS本轮尚无行情 symbol={symbol}，保留订阅待下轮检测")
            return False

    def universe(self):
        return self.cache.universe

    def precision(self, symbol):
        return self.cache.symbols_info.get(symbol, {}).get("quantityPrecision")

    def market_limits(self, symbol):
        return self.cache.symbols_info.get(symbol, {}).get("limits")

    async def positions_for_recovery(self, symbol):
        """单标的补查需要当前全部方向，不能复用本轮较早的账户快照。"""
        return await self.gateway.positions(symbol)

    async def account_equity(self):
        account = await self.gateway.account()
        return float(account["equity"])

    def note_bd_filter(self, passed: bool):
        self.gateway.diagnostics.note(
            "prefilter", "bd", "", "passed" if passed else "rejected"
        )

    async def account_positions(self, now):
        # 日报和紧随其后的刷新处于同一轮、同一把锁内，复用已确认的账户响应。
        if self.cache.positions_at != now:
            self.cache.retry_positions = True
            snapshot = await self.gateway.position_snapshot()
            self.cache.retry_positions = bool(snapshot.unverified)
            self.cache.positions = snapshot
            self.cache.positions_at = now
            if snapshot.unverified:
                self.logger.warning(
                    "持仓响应含异常行，保留未核实仓位，下一轮重试账户核对"
                )
        return self.cache.positions

    def positions_snapshot(self, now):
        return self.cache.positions if self.cache.positions_at == now else None

    def recovery_symbols(self):
        return tuple(self.cache.recovery)

    def require_position_recovery(self, symbol, side=None):
        self.cache.recovery[symbol] = side

    def resolve_position_recovery(self, symbol, *, matched_side=None):
        if matched_side is None or self.cache.recovery.get(symbol) == matched_side:
            self.cache.recovery.pop(symbol, None)

    async def bootstrap(self, now, *, verify_positions=False, prefetch=None):
        self._cycle_at = now
        await self.gateway.clock.sync()
        need_pool = not self.cache.universe
        need_account = (
            self.cache.retry_positions
            or verify_positions
            or (need_pool and self.cache.positions is None)
        )
        if need_pool and prefetch is not None:
            group, context = prefetch
            context.universe_request = group.create_task(
                self.refresh(now, positions=False)
            )
            need_pool = False
        if not need_pool and not need_account:
            return False
        return await self.refresh(now, metadata=need_pool, positions=need_account)

    async def refresh(self, now, *, metadata=True, positions=True):
        queries = []
        if metadata:
            queries.append(
                self.gateway.call(
                    self.gateway.market_client.rest_api.exchange_information
                )
            )
        if positions:
            queries.append(self.account_positions(now))
        results = await asyncio.gather(*queries, return_exceptions=True)
        if positions:
            account = results.pop()
            if isinstance(account, BaseException):
                self.logger.warning(
                    f"实际持仓核对失败:{type(account).__name__}，保留本地状态"
                )
        if not metadata:
            return False
        (response,) = results
        if isinstance(response, BaseException):
            reason = type(response).__name__
        elif not isinstance(response, dict) or not isinstance(
            response.get("symbols"), list
        ):
            reason = "结构无效"
        else:
            try:
                if self._update_contracts(response["symbols"]):
                    return True
                reason = "没有可交易的 USDT 合约"
            except ArithmeticError, ValueError, TypeError, LookupError:
                reason = "合约规则无效"
        action = "保留旧池" if self.cache.universe else "标的池为空，下轮扫描重试"
        self.logger.warning(f"交易对元数据刷新失败:{reason}，{action}")
        return False

    def _update_contracts(self, symbols):
        contracts = defaultdict(list)
        universe = {}
        for row in symbols:
            symbol = row.get("symbol") if isinstance(row, dict) else None
            if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
                self.logger.warning("忽略无法识别标的的交易对记录")
                continue
            contracts[symbol].append(row)
            if row.get("quoteAsset") == "USDT" and row.get("status") == "TRADING":
                universe[symbol] = None
        metadata = {}
        for symbol, rows in contracts.items():
            limits = MarketLimits.from_contracts(rows, symbol in universe)
            if symbol in universe and not limits.valid:
                self.logger.warning(f"{symbol}交易对状态或数量规则异常，暂停开仓和加仓")
            metadata[symbol] = {"quantityPrecision": limits.precision, "limits": limits}
        if not universe:
            self.cache.symbols_info.update(metadata)
            return False
        self.cache.symbols_info = metadata
        self.cache.universe = tuple(universe)
        return True

    async def fetch_bars(self, symbol, context):
        current = self._latest_bar(symbol)
        if current is None:
            return MarketBars()
        today = current[1][0]
        day = self.KLINE_INTERVAL_MS
        required = self.KLINE_LIMIT - 1
        try:
            history = self.cache.kline_history.get(symbol)
            if history is None or history[-1][0] != today - day:
                rows = await self.gateway.call(
                    self.gateway.market_client.rest_api.kline_candlestick_data,
                    symbol=symbol,
                    interval="1d",
                    start_time=today - required * day,
                    end_time=today - 1,
                    limit=required,
                )
                if (
                    not isinstance(rows, (list, tuple))
                    or not 1 <= len(rows) <= required
                ):
                    raise ValueError("历史日K数量无效")
                start = today - len(rows) * day
                history = tuple(
                    daily_bar(row, start + i * day) for i, row in enumerate(rows)
                )
                self.cache.kline_history[symbol] = history
            if len(history) < required:
                raise InsufficientKlineHistory(
                    f"{symbol}历史日K仅{len(history)}根，需要{required}根，本次跳过"
                )
            current = self._latest_bar(symbol)
            if current is None or current[1][0] != today:
                self.logger.warning(f"历史请求期间WS失效或跨日 symbol={symbol}")
                return MarketBars()
            quote_ms, bar = current
            return binance_bars((*history, bar), quote_ms=quote_ms)
        except InsufficientKlineHistory:
            raise
        except Exception:
            self.logger.exception(f"{symbol}获取历史K线失败")
            return MarketBars()

    def _current_5m(self, stamp: int | None) -> bool:
        return stamp is not None and stamp == _period_start(
            self.gateway.clock.now_ms(), self.FIVE_MIN_PERIOD_MS
        )

    def _utc_history_boundary_ms(self, dtn: datetime, period: str) -> int:
        if period not in ("1d", "1h"):
            raise ValueError(f"不支持的历史数据周期: {period}")
        stamp = (
            self.gateway.clock.now_ms()
            if dtn == self._cycle_at
            else int(dtn.timestamp() * 1000)
        )
        return _period_start(
            stamp, self.KLINE_INTERVAL_MS if period == "1d" else self.HOUR_MS
        )

    async def oi_5m(self, symbol, *, require_current=False):
        rows = await self._statistics(symbol, "oi")
        if (
            require_current
            and rows
            and not self._current_5m(bar_timestamp_ms(rows[-1]))
        ):
            return None
        return rows

    async def lsr_5m(self, symbol: str):
        return await self._statistics(symbol, "lsr")

    async def oi_history(
        self, symbol: str, dtn: datetime, period: str, *, require_current=False
    ):
        return await self._statistics(
            symbol, "oi", history=(dtn, period), require_current_history=require_current
        )

    async def lsr_1h(self, symbol: str, dtn: datetime):
        return await self._statistics(symbol, "lsr", history=(dtn, "1h"))

    async def _statistics(
        self,
        symbol: str,
        endpoint: Literal["oi", "lsr"],
        *,
        history: tuple[datetime, str] | None = None,
        require_current_history: bool = False,
    ):
        oi = endpoint == "oi"
        if history is None:
            period, limit = "5m", 1
            cache = self.cache.oi_5m if oi else self.cache.lsr_5m
            key = symbol
            boundary = None
        else:
            _, period = history
            boundary = self._utc_history_boundary_ms(*history)
            limit = self.OI_QUERY_LIMIT if oi else self.LONG_SHORT_RATIO_LIMIT
            cache = self.cache.oi_history if oi else self.cache.lsr_1h
            key = (symbol, period) if oi else symbol

        cached = cache.get(key)
        previous = bar_timestamp_ms(cached[-1]) if cached else None
        hit = self._current_5m(previous) if boundary is None else previous == boundary
        note = self.gateway.diagnostics.note
        if hit:
            note("cache", endpoint, period, "hit")
            return cached
        note("cache", endpoint, period, "lag_refetch" if cached else "miss")
        try:
            api = self.gateway.market_client.rest_api
            method = api.open_interest_statistics if oi else api.long_short_ratio
            rows = await self.gateway.call(
                method, symbol=symbol, period=period, limit=limit
            )
        except Exception as error:
            name = "持仓量" if oi else "多空比"
            self.logger.error(
                f"{symbol}获取{period}{name}数据失败: {type(error).__name__}: {error!r}"
            )
            return None if require_current_history else cache.get(key)

        if history is not None:
            # 请求期间可能跨周期或重新校时，过滤和严格读取使用同一响应时刻的边界。
            boundary = self._utc_history_boundary_ms(*history)
            rows = [
                row
                for row in (rows or [])
                if row.get("timestamp") is not None
                and int(row["timestamp"]) <= boundary
            ]
        if rows and len(rows) >= limit:
            latest = bar_timestamp_ms(rows[-1])
            if latest is not None and (previous is None or latest > previous):
                cache[key] = rows
        result = cache.get(key)
        status = "unchanged" if result is cached else "updated"
        note("cache_result", endpoint, period, status)
        if require_current_history and (
            not result
            or len(result) < limit
            or bar_timestamp_ms(result[-1]) != boundary
        ):
            return None
        return result

    async def bd_oi_windows(self, symbol, dtn: datetime):
        """BD 入池及开仓共用的最新持仓量和已完成日线持仓量。"""
        daily = await self.oi_history(symbol, dtn, "1d")
        if not daily or len(daily) < self.OI_QUERY_LIMIT:
            return None, None
        recent = await self.oi_5m(symbol)
        if not recent:
            return None, None
        completed = tuple(float(row["sumOpenInterest"]) for row in daily)
        latest = recent[-1]
        return oi_reading(float(latest["sumOpenInterest"]), latest), completed

    async def basis_rate(self, symbol: str) -> float:
        try:
            now = time.monotonic()
            cached = self.cache.basis_rate.get(symbol)
            if cached and now - cached["timestamp"] < self.BASIS_RATE_CACHE_TTL:
                return cached["data"]

            prices = await self.gateway.call(
                self.gateway.market_client.rest_api.mark_price, symbol=symbol
            )
            if not prices:
                return 0.0
            index = float(prices.get("indexPrice", 0))
            mark = float(prices.get("markPrice", 0))
            if index <= 0:
                return 0.0
            rate = (mark - index) / index
            self.cache.basis_rate[symbol] = {"data": rate, "timestamp": now}
            return rate
        except Exception as error:
            self.logger.error(f"{symbol} 获取基差率失败: {error!s}")
            return 0.0
