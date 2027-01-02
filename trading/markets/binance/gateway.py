import asyncio
import logging
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import quote_plus, urlsplit

from binance_common.configuration import ConfigurationRestAPI
from binance_common.errors import BadRequestError, NetworkError
from binance_common.utils import get_signature
from binance_sdk_derivatives_trading_portfolio_margin.derivatives_trading_portfolio_margin import (
    DerivativesTradingPortfolioMargin,
)
from binance_sdk_derivatives_trading_portfolio_margin.rest_api.models import (
    NewUmOrderPositionSideEnum,
    NewUmOrderSideEnum,
    NewUmOrderTypeEnum,
)
from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
)
from requests.adapters import HTTPAdapter

from trading.domain.market import AccountPositions
from trading.domain.numbers import positive_number
from trading.markets.binance.clock import BinanceClock
from trading.markets.binance.diagnostics import BinanceRequestDiagnostics
from trading.markets.binance.records import error_code, exchange_decimal

_logger = logging.getLogger("AutoTrade.BinanceGateway")


class ClockRejection(Exception):
    """原提交明确被拒，且已取得新的时间样本。尚未重发。"""


class DispatchExpired(Exception):
    """首发或拒单后的重试在派发前中止。"""


@contextmanager
def _before_dispatch(submitting: bool):
    try:
        yield
    except (Exception, asyncio.CancelledError) as error:
        if submitting:
            raise DispatchExpired from error
        raise


@dataclass(frozen=True, slots=True)
class OrderDispatch:
    retry: bool
    allowed_to_send: Callable[[], bool]


@dataclass(slots=True)
class _SigningAttempt:
    generation: int
    authorize: Callable[[], tuple[int, int]] | None = None
    raw: dict | list | None = None


class _SignedTime:
    def __init__(self, api, clock):
        self.api = api
        self.clock = clock
        self.attempt = ContextVar("binance_signing_attempt", default=None)

    def __call__(self, request):
        attempt = self.attempt.get()
        authorize = attempt.authorize if attempt else None
        with _before_dispatch(authorize is not None):
            # binance-common 4.4 在编码前覆盖时间戳。保留请求其余部分的编码和顺序。
            url = urlsplit(request.url)
            match = re.fullmatch(
                r"((?:[^&]+&)*)timestamp=[0-9]+&signature=[^&]+", url.query
            )
            if (
                not match
                or request.body
                or re.search(r"(?:^|&)(?:timestamp|signature)=", match[1])
            ):
                raise ValueError("币安签名参数格式异常")
            stamp, generation = (authorize or self.clock.read)()
            if attempt is not None:
                attempt.generation = generation
            query = f"{match[1]}timestamp={stamp}"
            signature = get_signature(self.api.configuration, query, self.api._signer)
            request.url = url._replace(
                query=f"{query}&signature={quote_plus(signature)}"
            ).geturl()
            return request


class BinanceGateway:
    API_TIMEOUT_SECONDS = 15
    RECV_WINDOW_MS = 60_000

    def __init__(
        self, *, market_client=None, papi_client=None, api_key=None, api_secret=None
    ):
        if market_client is None or papi_client is None:
            api_key = api_key or os.getenv("BINANCE_API_KEY")
            api_secret = api_secret or os.getenv("BINANCE_API_SECRET")
            if not api_key or not api_secret:
                raise ValueError("币安API密钥未配置")
            market_client = DerivativesTradingUsdsFutures(
                config_rest_api=ConfigurationRestAPI(
                    api_key=api_key, api_secret=api_secret, timeout=5000
                )
            )
            papi_client = DerivativesTradingPortfolioMargin(
                config_rest_api=ConfigurationRestAPI(
                    api_key=api_key, api_secret=api_secret, timeout=5000
                )
            )
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
            market_client.rest_api._session.mount("https://", adapter)
            market_client.rest_api._session.mount("http://", adapter)
        self.market_client, self.papi_client = market_client, papi_client
        self.clock = BinanceClock(self._server_time)
        session = papi_client.rest_api._session
        self._signing = _SignedTime(papi_client.rest_api, self.clock)
        session.auth = self._signing
        self._semaphore = asyncio.Semaphore(8)
        self._exchange_info_lock = asyncio.Lock()
        # 超时只能取消等待，旧请求尚未退出时还要能执行下一轮查询。
        self._exchange_workers = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="exchange-info"
        )
        self.diagnostics = BinanceRequestDiagnostics()
        for client, service in ((market_client, "fapi"), (papi_client, "papi")):
            session = client.rest_api._session
            session.hooks.setdefault("response", []).append(self._validate_response)
            self.diagnostics.attach(session, service)

    def close(self):
        self._exchange_workers.shutdown(wait=False, cancel_futures=True)

    def _validate_response(self, response, **kwargs):
        if 300 <= response.status_code < 400:
            raise ValueError("禁止重定向币安请求")
        if response.status_code >= 400:
            return
        path = urlsplit(response.url).path
        if path in (
            "/papi/v1/um/openOrders",
            "/papi/v1/um/algo/openAlgoOrders",
            "/papi/v1/um/positionRisk",
        ) and (
            response.status_code != 200
            or not response.content.lstrip().startswith(b"[")
        ):
            raise ValueError("币安挂单或持仓查询未返回有效数组")
        # SDK 会丢弃数组扩展字段和显式 null，不能把损坏的交易条件视为未提供。
        attempt = self._signing.attempt.get()
        if attempt and path in (
            "/papi/v1/um/positionRisk",
            "/papi/v1/account",
            "/papi/v1/um/leverage",
            "/papi/v1/um/order",
            "/fapi/v1/exchangeInfo",
        ):
            attempt.raw = response.json()

    @staticmethod
    def unwrap(data):
        if hasattr(data, "data") and callable(data.data):
            data = data.data()
        if isinstance(data, list):
            return [BinanceGateway.unwrap(x) for x in data]
        if isinstance(data, dict):
            return data
        if hasattr(data, "to_dict"):
            return data.to_dict()
        if hasattr(data, "model_dump"):
            return data.model_dump(by_alias=True, exclude_none=True)
        return data

    async def call(self, method, *args, **kwargs):
        attempt = self._signing.attempt.get() or _SigningAttempt(self.clock.generation)
        started = False

        def invoke():
            nonlocal started
            started = True
            with self._signing.attempt.set(attempt):
                return self.diagnostics.invoke(method, *args, **kwargs)

        metadata = method == self.market_client.rest_api.exchange_information
        try:
            async with self._exchange_info_lock if metadata else self._semaphore:
                if metadata:
                    work = asyncio.get_running_loop().run_in_executor(
                        self._exchange_workers, copy_context().run, invoke
                    )
                else:
                    work = asyncio.to_thread(invoke)
                result = await asyncio.wait_for(work, self.API_TIMEOUT_SECONDS)
        except NetworkError:
            # SDK 会把完整请求地址带入网络异常，不能向日志传播。
            raise NetworkError("币安网络请求失败") from None
        except (Exception, asyncio.CancelledError) as error:
            # 线程尚未启动时可撤销。进入 SDK 后，未见签名不等于请求未发送。
            if not started and attempt.authorize:
                raise DispatchExpired from error
            raise
        return attempt.raw if attempt.raw is not None else self.unwrap(result)

    def _time_request(self):
        # 与行情复用连接，不继承普通 GET 的多次退避和重试。
        api = self.market_client.rest_api
        with api._session.get(
            f"{api.configuration.base_path}/fapi/v1/time",
            timeout=1,
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ValueError("币安授时响应状态异常")
            return response.json()

    async def _server_time(self):
        return await self.call(self._time_request)

    async def _checked_submit(self, method, attempt, dispatch, **kwargs):
        loop = asyncio.get_running_loop()
        sending = asyncio.current_task()
        expired = False

        async def allowed():
            if expired or sending.cancelling() or not dispatch.allowed_to_send():
                raise DispatchExpired
            return self.clock.read()

        def authorize():
            return asyncio.run_coroutine_threadsafe(allowed(), loop).result(timeout=1)

        attempt.authorize = authorize
        try:
            return await self.call(method, **kwargs)
        finally:
            expired = True

    async def _signed(
        self, method, *, submit=False, dispatch: OrderDispatch | None = None, **kwargs
    ):
        with _before_dispatch(submit):
            await self.clock.sync()
        kwargs["recv_window"] = self.RECV_WINDOW_MS
        rejected = None
        for retry in (False, True):
            attempt = _SigningAttempt(self.clock.generation)
            try:
                with self._signing.attempt.set(attempt):
                    if dispatch is not None:
                        return await self._checked_submit(
                            method, attempt, dispatch, **kwargs
                        )
                    return await self.call(method, **kwargs)
            except BadRequestError as error:
                code = error_code(error)
                if (
                    retry
                    and code == -2013
                    and method == self.papi_client.rest_api.query_um_order
                ):
                    raise rejected from None
                if retry or code != -1021 or (dispatch is not None and dispatch.retry):
                    raise
                _logger.warning(
                    "币安签名时间被拒 stage=%s code=-1021",
                    getattr(method, "__name__", "papi"),
                )
                with _before_dispatch(submit):
                    refreshed = await self.clock.sync(rejected=attempt.generation)
                if not refreshed:
                    raise
                if submit:
                    raise ClockRejection from None
                rejected = error

    async def change_leverage(self, symbol, leverage):
        return await self._signed(
            self.papi_client.rest_api.change_um_initial_leverage,
            symbol=symbol,
            leverage=leverage,
        )

    async def account(self):
        info = await self._signed(self.papi_client.rest_api.account_information)
        margin = (
            self._amount(info["accountMaintMargin"])
            if "accountMaintMargin" in info
            else None
        )
        return {
            "available": self._amount(info["totalAvailableBalance"]),
            "equity": self._amount(info["accountEquity"]),
            "maintenance": margin,
            "status": info.get("accountStatus", "NORMAL"),
        }

    @staticmethod
    def _amount(raw):
        value = exchange_decimal(raw)
        if value is None:
            raise ValueError("账户金额无效")
        return value

    async def position_snapshot(self, symbol=None) -> AccountPositions:
        args = {"symbol": symbol} if symbol else {}
        rows = await self._signed(
            self.papi_client.rest_api.query_um_position_information, **args
        )
        if not isinstance(rows, list):
            raise TypeError("币安持仓响应不是列表")
        seen, unverified = set(), set()
        active = []
        for row in rows:
            code = row.get("symbol") if isinstance(row, dict) else None
            if (
                not isinstance(code, str)
                or not code
                or code != code.strip()
                or (symbol is not None and code != symbol)
            ):
                unverified.add(None)
                continue
            side, raw = row.get("positionSide"), row.get("positionAmt")
            if side not in ("LONG", "SHORT", "BOTH") or (code, side) in seen:
                unverified.add(code)
                continue
            seen.add((code, side))
            size = exchange_decimal(raw)
            if size == 0:
                continue
            if size is None or side == "BOTH":
                unverified.add(code)
                continue
            active.append(row)
        return AccountPositions(
            tuple(
                MappingProxyType(row.copy())
                for row in active
                if row["symbol"] not in unverified
            ),
            frozenset(unverified),
        )

    async def confirm_no_exposure(self, symbol):
        """仅明确无挂单且该标的所有方向均为空时允许解除待确认。"""
        await self.clock.sync()
        generation = self.clock.generation
        api = self.papi_client.rest_api
        for query in (
            api.query_all_current_um_open_orders,
            api.query_all_current_um_open_algo_orders,
        ):
            orders = await self._signed(query, symbol=symbol)
            if (
                generation != self.clock.generation
                or not isinstance(orders, list)
                or orders
            ):
                return False
        positions = await self.positions(symbol)
        return generation == self.clock.generation and not positions

    async def positions(self, symbol=None, position_side=None):
        snapshot = await self.position_snapshot(symbol)
        if snapshot.unverified:
            raise ValueError("币安持仓数据不完整，不能据此确认空仓或增加敞口")
        return [
            row
            for row in snapshot.rows
            if position_side is None or row["positionSide"] == position_side
        ]

    async def position_amount(self, symbol, position_side=None):
        try:
            rows = await self.positions(symbol, position_side)
            for row in reversed(rows):
                if row.get("symbol") == symbol:
                    return abs(float(row["positionAmt"])), positive_number(
                        row.get("entryPrice")
                    ) or 0.0
            return 0.0, 0.0
        except Exception as error:
            _logger.warning(
                "币安核仓失败 symbol=%s type=%s code=%s",
                symbol,
                type(error).__name__,
                error_code(error),
            )
            return None

    async def submit(
        self,
        symbol,
        side,
        position_side,
        amount,
        client_order_id,
        *,
        dispatch: OrderDispatch | None = None,
    ):
        with _before_dispatch(submitting=True):
            method = self.papi_client.rest_api.new_um_order
            params = {
                "symbol": symbol,
                "side": NewUmOrderSideEnum(side),
                "type": NewUmOrderTypeEnum("MARKET"),
                "quantity": amount,
                "position_side": NewUmOrderPositionSideEnum(position_side),
                "new_client_order_id": client_order_id,
            }
        return await self._signed(method, submit=True, dispatch=dispatch, **params)

    async def query_order(self, symbol, client_order_id):
        return await self._signed(
            self.papi_client.rest_api.query_um_order,
            symbol=symbol,
            orig_client_order_id=client_order_id,
        )
