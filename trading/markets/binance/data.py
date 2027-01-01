import asyncio
import datetime
import math
import random
import time
from dataclasses import dataclass, field
from decimal import Decimal

from trading.clock import market_time
from trading.domain.market import AccountPositions, MarketBars, OIReading
from trading.domain.numbers import positive_number
from trading.markets.base import InsufficientKlineHistory, MarketData
from trading.markets.binance.records import bar_timestamp_ms, binance_bars, oi_reading
from trading.markets.binance.stream import BinanceKlineStream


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
    bootstrap_attempted: bool = False
    retry_positions: bool = False
    positions: AccountPositions | None = None
    positions_at: datetime.datetime | None = None
    kline_history: dict = field(default_factory=dict)


class BinanceMarketData(MarketData):
    KLINE_LIMIT = 30
    LONG_SHORT_RATIO_LIMIT = 30
    OI_QUERY_LIMIT = 30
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
        self._subscribed_symbols = set()
        self._slot_events = {}
        self._latest_klines = {}
        self._slot_deadline = None
        self._subscribed_at_ns = None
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
        async with self._slot_lock:
            await self._unsubscribe_completed()
            if not self._slot_symbols:
                return ()
            if self._stream is not None and not self._stream.disconnected.is_set():
                try:
                    await self._subscribe_active()
                except Exception as error:
                    self._connection_failed(error)
        if self._ws_task is None or self._ws_task.done():
            self._ws_task = asyncio.create_task(self._ws_loop())
        return tuple(sorted(self._slot_symbols))

    async def _subscribe_active(self):
        added = self._slot_symbols - self._subscribed_symbols
        if added:
            await self._stream.subscribe_batch(sorted(added))
            self._subscribed_symbols.update(added)
            self.logger.info(
                f"WS新增订阅:{len(added)} 保留订阅:{len(self._subscribed_symbols)}"
            )
        # 首次连接/重连只接受确认订阅后的事件，已有连接增量订阅不打断其他行情。
        if self._active_generation is None:
            self._subscribed_at_ns = time.monotonic_ns()
            self._active_generation = self._connection_generation

    async def end_slot(self):
        self._slot_events.clear()
        self._slot_deadline = None
        async with self._slot_lock:
            await self._unsubscribe_completed()
        if self._slot_symbols:
            self.logger.info(f"WS继续保留待处理标的:{len(self._slot_symbols)}")

    async def _unsubscribe_completed(self):
        completed = sorted(self._subscribed_symbols - self._slot_symbols)
        if completed and self._stream is not None:
            try:
                await self._stream.unsubscribe_batch(completed)
                self._subscribed_symbols.difference_update(completed)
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
        self.logger.warning(f"币安K线WS连接异常:{type(error).__name__}，准备重连")
        if not self._closing and not self._disconnect_notified:
            self._disconnect_notified = True
            if self._disconnect_notifier is not None:
                task = asyncio.create_task(
                    self._notify_disconnect(type(error).__name__)
                )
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
                        generation = self._connection_generation
                        self._stream = BinanceKlineStream(
                            lambda data, generation=generation: self._handle_ws_message(
                                data, generation
                            )
                        )
                        await self._stream.open()
                        self._subscribed_symbols.clear()
                        await self._subscribe_active()
                    self.logger.info("币安K线WS连接已建立（官方SDK market）")
                # SDK处理Ping/Pong；仅在接收结束、异常或轮换时恢复连接。
                await self._stream.disconnected.wait()
                raise ConnectionError("WS连接关闭或轮换")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._connection_failed(error)
                await asyncio.sleep(
                    random.uniform(self._reconnect_delay * 0.5, self._reconnect_delay)
                )
                self._reconnect_delay = min(self._reconnect_delay * 2, 30)

    async def close(self):
        self._closing = True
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
        self._subscribed_symbols.clear()

    @classmethod
    def _valid_ohlcv(cls, row):
        try:
            o, high, low, c, v = map(float, row[1:6])
            return (
                all(math.isfinite(x) for x in (o, high, low, c, v))
                and 0 < low <= min(o, c) <= max(o, c) <= high
                and v >= 0
            )
        except TypeError, ValueError, OverflowError:
            return False

    def _handle_ws_message(self, payload, generation):
        if generation != self._active_generation or self._closing:
            return
        payload = payload.get("data", payload) if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or payload.get("e") != "kline":
            return
        k = payload.get("k")
        if not isinstance(k, dict):
            return
        symbol = k.get("s")
        if (
            symbol not in self._subscribed_symbols
            or symbol not in self._slot_symbols
            or payload.get("s") != symbol
            or k.get("i") != "1d"
        ):
            return
        try:
            now_ms = self.gateway.clock.now_ms()
            d = now_ms // self.KLINE_INTERVAL_MS * self.KLINE_INTERVAL_MS
            event_ms = payload["E"]
            if (
                type(event_ms) is not int
                or type(k["t"]) is not int
                or k["t"] != d
                or k.get("T") != d + self.KLINE_INTERVAL_MS - 1
                or k.get("x") is not False
            ):
                return
            if event_ms <= self.gateway.clock.at_ms(self._subscribed_at_ns):
                return
            row = (d, k["o"], k["h"], k["l"], k["c"], k["v"])
            if not self._valid_ohlcv(row):
                return
            previous = self._latest_klines.get(symbol)
            if previous is not None and event_ms <= previous[0]:
                return
            self._latest_klines[symbol] = (event_ms, row)
            self._reconnect_delay = 1.0
            event = self._slot_events.get(symbol)
            if event is not None:
                event.set()
            if previous is None:
                self.logger.debug(f"WS首条行情收到 symbol={symbol} open_time={d}")
            if self._disconnect_notified:
                self._disconnect_notified = False
                self.logger.info("币安K线WS行情已恢复")
        except KeyError, TypeError, ValueError, OverflowError:
            return

    def _latest_bar(self, symbol):
        value = self._latest_klines.get(symbol)
        now_ms = self.gateway.clock.now_ms()
        if (
            value is None
            or self._active_generation is None
            or (
                self._subscribed_at_ns is not None
                and value[0] <= self.gateway.clock.at_ms(self._subscribed_at_ns)
            )
            or self._slot_deadline is None
            or time.monotonic() >= self._slot_deadline
            or value[1][0] != now_ms // self.KLINE_INTERVAL_MS * self.KLINE_INTERVAL_MS
        ):
            return None
        return value

    def retry_quote(self, symbol, signal):
        if signal is None or signal.quote_ms is None:
            return None
        current = self._latest_bar(symbol)
        now = self.gateway.clock.now_ms()
        if (
            current is None
            or not signal.quote_ms <= current[0] <= now + 500
            or now - signal.quote_ms >= 55_000
            or not (
                signal.quote_ms // self.FIVE_MIN_PERIOD_MS
                == current[0] // self.FIVE_MIN_PERIOD_MS
                == now // self.FIVE_MIN_PERIOD_MS
            )
            or (
                self._subscribed_at_ns is not None
                and signal.quote_ms <= self.gateway.clock.at_ms(self._subscribed_at_ns)
            )
        ):
            return None
        return tuple(map(float, current[1][2:6]))

    def cached_current_oi(self, symbol) -> float | None:
        cached = self.cache.oi_5m.get(symbol)
        if not cached or not self._is_current_5m_bar(cached[-1]):
            return None
        return positive_number(cached[-1].get("sumOpenInterest"))

    def retry_oi_matches(self, symbol, signal):
        reading = signal.reversal_oi_5m if signal.reversal is True else signal.oi_5m
        if not isinstance(reading, OIReading):
            return True
        now = self.gateway.clock.now_ms()
        if reading.time_ms != now // self.FIVE_MIN_PERIOD_MS * self.FIVE_MIN_PERIOD_MS:
            return False
        peak = (
            signal.reversal_oi_1h_peak if signal.reversal is True else signal.oi_1h_peak
        )
        if isinstance(peak, OIReading) and peak.time_ms != now // 3_600_000 * 3_600_000:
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

    async def positions_for_recovery(self, symbol):
        """单标的补查需要当前全部方向，不能复用本轮较早的账户快照。"""
        return await self.gateway.positions(symbol)

    async def account_equity(self):
        account = await self.gateway.account()
        return account["equity"]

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

    async def bootstrap(self, now, *, verify_positions=False):
        self._cycle_at = now
        await self.gateway.clock.sync()
        if self.cache.bootstrap_attempted or self.cache.universe:
            self.cache.bootstrap_attempted = True
            if self.cache.retry_positions or verify_positions:
                try:
                    await self.account_positions(now)
                except Exception:
                    self.logger.exception("重试账户核对失败，保留本地状态")
            return False
        self.cache.bootstrap_attempted = True
        try:
            return await self.refresh(now)
        except Exception:
            self.logger.exception("首次交易对获取失败，等待每日刷新")
            return False

    async def refresh(self, now):
        response, positions = await asyncio.gather(
            self.gateway.call(self.gateway.market_client.rest_api.exchange_information),
            self.account_positions(now),
            return_exceptions=True,
        )
        if isinstance(positions, BaseException):
            self.logger.warning(
                f"实际持仓核对失败:{type(positions).__name__}，保留本地状态"
            )
        if isinstance(response, BaseException):
            self.logger.warning(
                f"交易对元数据刷新失败:{type(response).__name__}，保留旧池"
            )
            return False
        metadata = {}
        try:
            if not isinstance(response, dict) or not isinstance(
                response.get("symbols"), list
            ):
                raise ValueError("交易对元数据结构无效")
            for row in response["symbols"]:
                if row["quoteAsset"] != "USDT" or row["status"] != "TRADING":
                    continue
                precision = row["quantityPrecision"]
                if not isinstance(precision, int) or precision < 0:
                    raise ValueError("交易对数量精度无效")
                metadata[row["symbol"]] = {
                    "quotePrecision": row["quotePrecision"],
                    "quantityPrecision": Decimal(f"1e-{precision}"),
                }
        except (KeyError, TypeError, ValueError) as error:
            self.logger.warning(
                f"交易对元数据解析失败:{type(error).__name__}，保留旧池"
            )
            return False
        if not metadata:
            return False
        self.cache.symbols_info = metadata
        self.cache.universe = tuple(metadata)
        self.cache.bootstrap_attempted = True
        return True

    async def fetch_bars(self, symbol, context):
        current = self._latest_bar(symbol)
        if current is None:
            return MarketBars()
        d = current[1][0]
        try:
            history = self.cache.kline_history.get(symbol)
            # 唯一写入入口已完整校验并转为不可变元组；复用时只检查周期边界。
            if history is None or history[-1][0] != d - self.KLINE_INTERVAL_MS:
                history = await self.gateway.call(
                    self.gateway.market_client.rest_api.kline_candlestick_data,
                    symbol=symbol,
                    interval="1d",
                    start_time=d - 29 * self.KLINE_INTERVAL_MS,
                    end_time=d - 1,
                    limit=29,
                )
                if not self._valid_history(history, d):
                    raise ValueError("历史日K数量/日期/数值无效")
                history = tuple(tuple(row[:6]) for row in history)
                self.cache.kline_history[symbol] = history
            if len(history) < 29:
                raise InsufficientKlineHistory(
                    f"{symbol}历史日K仅{len(history)}根，需要29根，本次跳过"
                )
            current = self._latest_bar(symbol)
            if current is None or current[1][0] != d:
                self.logger.warning(f"历史请求期间WS失效或跨日 symbol={symbol}")
                return MarketBars()
            quote_ms, bar = current
            return binance_bars((*history, bar), quote_ms=quote_ms)
        except InsufficientKlineHistory:
            raise
        except Exception:
            self.logger.exception(f"{symbol}获取历史K线失败")
            return MarketBars()

    @classmethod
    def _valid_history(cls, rows, d):
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 29:
            return False
        for i, row in enumerate(rows):
            if (
                not isinstance(row, (list, tuple))
                or len(row) < 6
                or type(row[0]) is not int
            ):
                return False
            if row[0] != d - (
                len(rows) - i
            ) * cls.KLINE_INTERVAL_MS or not cls._valid_ohlcv(row):
                return False
        return True

    def _is_current_5m_bar(self, item) -> bool:
        """缓存那根是否已是当前5m边界那根：对上就不用再拉（时间戳是收盘时刻）"""
        timestamp_ms = bar_timestamp_ms(item)
        if timestamp_ms is None:
            return False
        period_ms = self.FIVE_MIN_PERIOD_MS
        return timestamp_ms == self.gateway.clock.now_ms() // period_ms * period_ms

    @staticmethod
    def _is_newer_bar(fetched, cached) -> bool:
        """拉回来的比缓存里那根新才值得换；没缓存时任何带时间戳的都算新"""
        fetched_ms = bar_timestamp_ms(fetched)
        if fetched_ms is None:
            return False
        if not cached:
            return True
        cached_ms = bar_timestamp_ms(cached[-1])
        return cached_ms is None or fetched_ms > cached_ms

    async def oi_5m(self, symbol, *, require_current=False):
        rows = await self._get_5m_data(
            symbol,
            self.cache.oi_5m,
            self.gateway.market_client.rest_api.open_interest_statistics,
            "持仓量",
        )
        if require_current and rows and not self._is_current_5m_bar(rows[-1]):
            return None
        return rows

    async def _get_5m_data(self, symbol, cache, api_method, data_name):
        """缓存已是当期那根就不拉；否则拉回来比时间戳，更新才换缓存，最后都用缓存。"""
        cached = cache.get(symbol)
        endpoint = "oi" if cache is self.cache.oi_5m else "lsr"
        if cached and self._is_current_5m_bar(cached[-1]):
            self.gateway.diagnostics.note("cache", endpoint, "5m", "hit")
            return cached
        self.gateway.diagnostics.note(
            "cache", endpoint, "5m", "lag_refetch" if cached else "miss"
        )

        try:
            data = await self.gateway.call(
                api_method,
                symbol=symbol,
                period="5m",
                limit=1,
            )
        except Exception as e:
            self.logger.error(
                f"{symbol}获取5m{data_name}数据失败: {type(e).__name__}: {e!r}"
            )
            return cache.get(symbol)

        if data and self._is_newer_bar(data[-1], cached):
            cache[symbol] = data
        self.gateway.diagnostics.note(
            "cache_result",
            endpoint,
            "5m",
            "updated" if cache.get(symbol) is not cached else "unchanged",
        )
        return cache.get(symbol)

    def _utc_history_boundary_ms(self, dtn: datetime.datetime, period: str) -> int:
        """返回历史序列当前可用的UTC周期边界，仅支持1d和1h。"""
        if period not in ("1d", "1h"):
            raise ValueError(f"不支持的历史数据周期: {period}")
        stamp = (
            self.gateway.clock.now_ms()
            if dtn == self._cycle_at
            else int(dtn.timestamp() * 1000)
        )
        interval = self.KLINE_INTERVAL_MS if period == "1d" else 3_600_000
        return stamp // interval * interval

    async def oi_history(
        self, symbol: str, dtn: datetime, period: str, *, require_current=False
    ):
        """按周期缓存完整OI；require_current 禁止返回落后当前边界的兜底缓存。"""
        available_before_ts = self._utc_history_boundary_ms(dtn, period)
        cache_key = (symbol, period)
        cached = self.cache.oi_history.get(cache_key)
        if cached and bar_timestamp_ms(cached[-1]) == available_before_ts:
            self.gateway.diagnostics.note("cache", "oi", period, "hit")
            return cached
        self.gateway.diagnostics.note(
            "cache", "oi", period, "lag_refetch" if cached else "miss"
        )

        try:
            oi_history = await self.gateway.call(
                self.gateway.market_client.rest_api.open_interest_statistics,
                symbol=symbol,
                period=period,
                limit=self.OI_QUERY_LIMIT,
            )
        except Exception as e:
            self.logger.error(
                f"{symbol}获取{period}持仓量数据失败: {type(e).__name__}: {e!r}"
            )
            return None if require_current else self.cache.oi_history.get(cache_key)

        available_before_ts = self._utc_history_boundary_ms(dtn, period)
        available_oi = [
            item
            for item in (oi_history or [])
            if item.get("timestamp") is not None
            and int(item["timestamp"]) <= available_before_ts
        ]
        if len(available_oi) >= self.OI_QUERY_LIMIT and self._is_newer_bar(
            available_oi[-1], cached
        ):
            self.cache.oi_history[cache_key] = available_oi
        self.gateway.diagnostics.note(
            "cache_result",
            "oi",
            period,
            "updated"
            if self.cache.oi_history.get(cache_key) is not cached
            else "unchanged",
        )
        result = self.cache.oi_history.get(cache_key)
        if require_current and (
            not result
            or len(result) < self.OI_QUERY_LIMIT
            or bar_timestamp_ms(result[-1]) != available_before_ts
        ):
            return None
        return result

    async def bd_oi_windows(self, symbol, dtn: datetime):
        """BD 入池及开仓共用的最新持仓量和已完成日线持仓量。"""
        oi_1d = await self.oi_history(symbol, dtn, "1d")
        if not oi_1d or len(oi_1d) < self.OI_QUERY_LIMIT:
            return None, None

        oi_5m = await self.oi_5m(symbol)
        if not oi_5m:
            return None, None
        latest_oi_5m = oi_5m[-1]

        completed = tuple(float(item["sumOpenInterest"]) for item in oi_1d)
        latest = oi_reading(float(latest_oi_5m["sumOpenInterest"]), latest_oi_5m)
        return latest, completed

    async def lsr_1h(self, symbol: str, dtn: datetime):
        """缓存BZ做多所需的1h多空人数比，末根对上UTC小时边界就不拉。"""
        available_before_ts = self._utc_history_boundary_ms(dtn, "1h")

        cached = self.cache.lsr_1h.get(symbol)
        if cached and bar_timestamp_ms(cached[-1]) == available_before_ts:
            self.gateway.diagnostics.note("cache", "lsr", "1h", "hit")
            return cached
        self.gateway.diagnostics.note(
            "cache", "lsr", "1h", "lag_refetch" if cached else "miss"
        )

        try:
            data = await self.gateway.call(
                self.gateway.market_client.rest_api.long_short_ratio,
                symbol=symbol,
                period="1h",
                limit=self.LONG_SHORT_RATIO_LIMIT,
            )
        except Exception as e:
            self.logger.error(
                f"{symbol}获取1h多空比数据失败: {type(e).__name__}: {e!r}"
            )
            return self.cache.lsr_1h.get(symbol)

        available_before_ts = self._utc_history_boundary_ms(dtn, "1h")
        available_lsr = [
            item
            for item in (data or [])
            if item.get("timestamp") is not None
            and int(item["timestamp"]) <= available_before_ts
        ]
        if len(available_lsr) >= self.LONG_SHORT_RATIO_LIMIT and self._is_newer_bar(
            available_lsr[-1], cached
        ):
            self.cache.lsr_1h[symbol] = available_lsr
        self.gateway.diagnostics.note(
            "cache_result",
            "lsr",
            "1h",
            "updated" if self.cache.lsr_1h.get(symbol) is not cached else "unchanged",
        )
        return self.cache.lsr_1h.get(symbol)

    async def lsr_5m(self, symbol: str):
        return await self._get_5m_data(
            symbol,
            self.cache.lsr_5m,
            self.gateway.market_client.rest_api.long_short_ratio,
            "多空比",
        )

    async def basis_rate(self, symbol: str) -> float:
        try:
            current_time = time.monotonic()
            cache_entry = self.cache.basis_rate.get(symbol)
            if (
                cache_entry
                and (current_time - cache_entry["timestamp"])
                < self.BASIS_RATE_CACHE_TTL
            ):
                return cache_entry["data"]

            premium_index = await self.gateway.call(
                self.gateway.market_client.rest_api.mark_price,
                symbol=symbol,
            )
            if not premium_index:
                return 0.0

            index_price = float(premium_index.get("indexPrice", 0))
            mark_price = float(premium_index.get("markPrice", 0))

            if index_price <= 0:
                return 0.0

            basis_rate = (mark_price - index_price) / index_price

            self.cache.basis_rate[symbol] = {
                "data": basis_rate,
                "timestamp": current_time,
            }

            return basis_rate
        except Exception as e:
            self.logger.error(f"{symbol} 获取基差率失败: {e!s}")
            return 0.0
