import asyncio
import datetime
import json
import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType

import aiohttp
import pandas as pd

from trading.clock import MARKET_TIMEZONE, market_time
from trading.domain.market import MarketBars
from trading.markets.base import MarketContext, MarketData


def ashare_bars(data, *, quote_ms=None):
    if data.empty:
        return MarketBars()
    times = tuple(data["date"]) if "date" in data else tuple(range(len(data)))
    return MarketBars(
        times,
        *(
            tuple(float(v) for v in data[c])
            for c in ("open", "high", "low", "close", "volume")
        ),
        quote_ms=quote_ms,
    )


@dataclass
class AshareCache:
    history: dict = field(default_factory=dict)
    calendar: pd.Series | None = None
    calendar_loaded_on: datetime.date | None = None
    trading_dates: list[str] = field(default_factory=list)


class AshareMarketData(MarketData):
    """腾讯行情、东方财富涨停池、新浪交易日历；只使用现有HTTP依赖。"""

    TRADING_DAYS_LOOKBACK = 20
    MAX_QUOTE_AGE = datetime.timedelta(minutes=5)
    HEADERS = MappingProxyType(
        {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://finance.qq.com/",
        }
    )

    def __init__(self, http, logger):
        self.http, self.logger = http, logger
        self.cache = AshareCache()

    async def _request(self, url, *, params=None):
        for attempt in range(2):
            try:
                session = await self.http.get()
                async with session.get(
                    url, params=params, headers=self.HEADERS
                ) as response:
                    response.raise_for_status()
                    text = (await response.text()).strip()
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    wrapper = re.fullmatch(
                        r"[A-Za-z_$][\w.$]*\s*\((.*)\)\s*;?", text, re.DOTALL
                    )
                    if wrapper is None:
                        raise ValueError("行情响应不是JSON/JSONP")
                    payload = json.loads(wrapper.group(1))
            except TimeoutError, aiohttp.ClientError, ValueError:
                if attempt:
                    raise
                await asyncio.sleep(0.25)
            else:
                if not isinstance(payload, dict):
                    raise ValueError("行情响应结构无效")
                return payload

    @staticmethod
    def _symbol(code):
        if not isinstance(code, str) or re.fullmatch(r"\d{6}", code) is None:
            raise ValueError("股票代码格式无效")
        return ("sh" if code.startswith("6") else "sz") + code

    @staticmethod
    def _ohlcv(values, *, realtime=False):
        bar = dict(
            zip(
                ("open", "high", "low", "close", "volume"),
                map(float, values),
                strict=True,
            )
        )
        if not all(math.isfinite(value) for value in bar.values()):
            raise ValueError("OHLCV含非有限数值")
        if (
            any(bar[key] <= 0 for key in ("open", "high", "low", "close"))
            or bar["volume"] < 0
        ):
            raise ValueError("OHLCV价格/成交量无效")
        if (
            not bar["low"]
            <= min(bar["open"], bar["close"])
            <= max(bar["open"], bar["close"])
            <= bar["high"]
        ):
            raise ValueError("OHLC价格范围不一致")
        if realtime and bar["volume"] == 0:
            raise ValueError("当日没有成交，暂不使用行情")
        # 腾讯日线和行情快照成交量均为手，保持策略单位。
        return bar

    async def is_trading_day(self, now):
        dates = await self.trading_calendar(now)
        return dates is not None and bool(
            (dates == pd.Timestamp(market_time(now).date())).any()
        )

    async def context(self, now):
        if not (9, 30) <= (now.hour, now.minute) < (15, 0):
            return None
        today = now.strftime("%Y-%m-%d")
        if not self.cache.trading_dates or self.cache.trading_dates[0] != today:
            self.cache.trading_dates = await self.recent_dates(now)
            self.cache.history.clear()
            if self.cache.trading_dates and self.cache.trading_dates[0] != today:
                return None
        if not self.cache.trading_dates:
            return MarketContext(
                now,
                (
                    now - datetime.timedelta(days=self.TRADING_DAYS_LOOKBACK * 3)
                ).strftime("%Y-%m-%d"),
                today,
                True,
            )
        return MarketContext(
            now, self.cache.trading_dates[-1], self.cache.trading_dates[0]
        )

    async def limit_up_pool(self, now):
        if not await self.is_trading_day(now):
            return (), None
        dates = await self.recent_dates(now)
        if not dates or dates[0] != now.strftime("%Y-%m-%d"):
            return (), None
        payload = await self._request(
            "https://push2ex.eastmoney.com/getTopicZTPool",
            params={
                "ut": "7eea3edcaed734bea9cbfc24409ed989",
                "dpt": "wz.ztzt",
                "Pageindex": 0,
                "pagesize": 10000,
                "sort": "fbt:asc",
                "date": now.strftime("%Y%m%d"),
            },
        )
        if payload.get("rc") != 0:
            raise ValueError("东方财富涨停池响应失败")
        data = payload.get("data")
        if data is None:
            return (), None
        rows = data["pool"]
        if not isinstance(rows, list):
            raise ValueError("东方财富涨停池结构无效")
        total = data.get("tc")
        if type(total) is not int or total < 0 or total != len(rows):
            raise ValueError("东方财富涨停池总数缺失或与实际数量不一致")
        if not rows:
            return (), None
        if len(rows) >= 10000:
            raise ValueError("涨停池达到请求上限，不能确认完整性")
        selected = {}
        for row in rows:
            code, name = row["c"], row["n"]
            self._symbol(code)
            if code in selected or not isinstance(name, str) or not name:
                raise ValueError("涨停池名称缺失或代码重复")
            selected[code] = name
        return tuple(selected.items()), MarketContext(now, dates[-1], dates[0])

    def invalidate_history(self):
        self.cache.trading_dates.clear()
        self.cache.history.clear()

    async def daily_bar(self, code, *, now=None):
        now = market_time(now)
        try:
            payload = await self._quote_payload(code)
            return self._current_bar(code, payload, now)
        except Exception as error:
            self.logger.warning(
                f"{code} 获取腾讯当日行情失败:{type(error).__name__}: {error}"
            )
            return None

    def _current_bar(self, code, payload, now):
        quote = payload["qt"][self._symbol(code)]
        if quote[2] != code:
            raise ValueError("腾讯行情股票代码不匹配")
        quote_time = datetime.datetime.strptime(quote[30], "%Y%m%d%H%M%S").replace(
            tzinfo=MARKET_TIMEZONE
        )
        if quote_time.date() != now.date() or quote_time > now + datetime.timedelta(
            minutes=1
        ):
            raise ValueError("腾讯行情日期/时间不匹配")
        expected = now
        if (11, 30) <= (now.hour, now.minute) < (13, 0):
            expected = now.replace(hour=11, minute=30, second=0, microsecond=0)
        elif now.hour >= 15:
            expected = now.replace(hour=15, minute=0, second=0, microsecond=0)
        if expected - quote_time > self.MAX_QUOTE_AGE:
            raise ValueError("腾讯当日行情已过期")
        bar = self._ohlcv((quote[i] for i in (5, 33, 34, 3, 6)), realtime=True)
        bar["quote_ms"] = int(quote_time.timestamp() * 1000)
        return bar

    async def _quote_payload(self, code):
        symbol = self._symbol(code)
        payload = await self._request(
            "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
            params={"param": f"{symbol},day,,,30,qfq"},
        )
        if payload.get("code") != 0:
            raise ValueError("腾讯行情响应失败")
        return payload["data"][symbol]

    async def trading_calendar(self, today=None):
        anchor = market_time(today).date()
        loaded_on = market_time().date()
        if (
            self.cache.calendar is not None
            and self.cache.calendar_loaded_on == loaded_on
        ):
            cached = self.cache.calendar
            return (
                cached
                if cached.iloc[0] <= pd.Timestamp(anchor) <= cached.iloc[-1]
                else None
            )
        try:
            url = "https://finance.sina.com.cn/realstock/company/klc_td_sh.txt"
            for attempt in range(2):
                try:
                    session = await self.http.get()
                    async with session.get(url, headers=self.HEADERS) as response:
                        response.raise_for_status()
                        dates = self._decode_calendar(await response.text())
                    break
                except TimeoutError, aiohttp.ClientError, ValueError:
                    if attempt:
                        raise
                    await asyncio.sleep(0.25)
            dates = pd.Series(
                sorted(set([*dates, pd.Timestamp("1992-05-04")])),
                dtype="datetime64[ns]",
            )
            if (
                len(dates) < self.TRADING_DAYS_LOOKBACK
                or not dates.iloc[0] <= pd.Timestamp(anchor) <= dates.iloc[-1]
            ):
                raise ValueError("新浪交易日历不完整")
            self.cache.calendar = dates
            self.cache.calendar_loaded_on = loaded_on
        except Exception as error:
            self.logger.error(f"获取新浪交易日历失败:{type(error).__name__}: {error}")
        cached = self.cache.calendar
        return (
            cached
            if cached is not None
            and cached.iloc[0] <= pd.Timestamp(anchor) <= cached.iloc[-1]
            else None
        )

    @staticmethod
    def _decode_calendar(payload):
        # 新浪KLC交易日历：6位字符按低位优先读取，日期使用工作日游程编码。
        match = re.fullmatch(
            r'\s*var datelist=("[A-Za-z0-9+/]+");\s*var KLC_TD_SH=datelist;\s*', payload
        )
        if match is None:
            raise ValueError("新浪交易日历响应格式无效")
        encoded = json.loads(match.group(1))
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        digits = [alphabet.index(c) for c in encoded]
        bit = 0

        def read(width):
            nonlocal bit
            if width < 0 or width > 30 or bit + width > len(digits) * 6:
                raise ValueError("新浪交易日历位流截断或长度无效")
            value = 0
            for shift in range(width):
                value |= ((digits[bit // 6] >> (bit % 6)) & 1) << shift
                bit += 1
            return value

        if read(12) != 139 or (63 ^ read(6)) > 1:
            raise ValueError("新浪交易日历编码版本无效")
        day = read(18) - 1
        end = read(18)
        length = 0
        remaining = -1
        dates = []
        while day < end:
            day += 1
            if day % 7 in (3, 4):
                day += 5 - day % 7
            date = pd.Timestamp("1970-01-01") + pd.Timedelta(days=7657 + day)
            if remaining <= 0:
                if read(1):
                    sign = 2 * read(1) - 1
                    count = 1
                    while read(1):
                        count += 1
                    length += sign * count
                remaining = read(3 * length) + 1
                if not dates:
                    dates.append(date)
                    remaining -= 1
            else:
                dates.append(date)
            remaining -= 1
        return dates

    async def recent_dates(self, today=None, days=None):
        today = market_time(today)
        days = self.TRADING_DAYS_LOOKBACK if days is None else days
        dates = await self.trading_calendar(today)
        if dates is None:
            return []
        recent = (
            dates[dates <= pd.Timestamp(today.date())]
            .sort_values(ascending=False)
            .iloc[:days]
        )
        return [item.strftime("%Y-%m-%d") for item in recent]

    async def following_dates(self, today, days=2, *, calendar=None):
        today = market_time(today)
        if (
            calendar is None
            or calendar.empty
            or pd.Timestamp(today.date()) < calendar.iloc[0]
        ):
            calendar = await self.trading_calendar(today)
        if calendar is None:
            return []
        following = calendar[calendar > pd.Timestamp(today.date())].iloc[:days]
        return [item.strftime("%Y-%m-%d") for item in following]

    async def reopen_timestamp(self, today, *, calendar=None):
        following = await self.following_dates(today, days=2, calendar=calendar)
        if len(following) < 2:
            return None
        return (
            datetime.datetime.strptime(following[1], "%Y-%m-%d")
            .replace(tzinfo=MARKET_TIMEZONE)
            .timestamp()
        )

    async def fetch_bars(self, code, context):
        end_date = pd.Timestamp(
            context.end_date or market_time(context.now).date()
        ).normalize()
        start_date = pd.Timestamp(context.start_date or "1970-01-01").normalize()
        if end_date.date() != market_time(context.now).date():
            return MarketBars()
        try:
            payload = await self._quote_payload(code)
            current_bar = self._current_bar(code, payload, market_time(context.now))
            rows = payload.get("qfqday")
            if not isinstance(rows, list) or not rows:
                raise ValueError("腾讯前复权历史日线为空")
            records = []
            for row in rows:
                date = pd.Timestamp(datetime.datetime.strptime(row[0], "%Y-%m-%d"))
                if start_date <= date < end_date:
                    records.append(
                        {"date": date, **self._ohlcv(row[i] for i in (1, 3, 4, 2, 5))}
                    )
            if not records:
                raise ValueError("指定日期范围无历史日线")
            history = pd.DataFrame(records)
            if (
                history["date"].duplicated().any()
                or not history["date"].is_monotonic_increasing
            ):
                raise ValueError("腾讯历史日线乱序或重复")
            quote_ms = current_bar.pop("quote_ms")
            return ashare_bars(
                pd.concat(
                    [history, pd.DataFrame([{"date": end_date, **current_bar}])],
                    ignore_index=True,
                ),
                quote_ms=quote_ms,
            )
        except Exception as error:
            self.logger.warning(
                f"{code} 获取腾讯K线失败:{type(error).__name__}: {error}"
            )
            return MarketBars()
