import asyncio
import logging
import math
import os
import re
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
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
from trading.markets.binance.records import error_code

_logger = logging.getLogger("AutoTrade.BinanceGateway")


class ClockRejection(Exception):
    """原提交明确被拒，且已取得新的时间样本。尚未重发。"""


class DispatchExpired(Exception):
    """派发前已失效，确定没有发送。"""


@dataclass(frozen=True, slots=True)
class OrderDispatch:
    retry: bool
    allowed_to_send: Callable[[], bool]


@dataclass(slots=True)
class _SigningAttempt:
    generation: int
    authorize: Callable[[], tuple[int, int]] | None = None


class _SignedTime:
    def __init__(self, api, clock):
        self.api = api
        self.clock = clock
        self.attempt = ContextVar("binance_signing_attempt", default=None)

    def __call__(self, request):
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
        attempt = self.attempt.get()
        if attempt is not None and attempt.authorize is not None:
            stamp, generation = attempt.authorize()
        else:
            stamp, generation = self.clock.read()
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
        session.hooks["response"].append(self._validate_response)
        self._semaphore = asyncio.Semaphore(8)
        self.diagnostics = BinanceRequestDiagnostics()
        for client, service in ((market_client, "fapi"), (papi_client, "papi")):
            self.diagnostics.attach(client.rest_api._session, service)

    @staticmethod
    def _validate_response(response, **kwargs):
        if 300 <= response.status_code < 400:
            raise ValueError("禁止重定向币安签名请求")
        if response.request.method != "GET" or response.status_code >= 400:
            return
        # SDK 的数组模型会把 {} 解成 []，必须在转换前区分异常响应和空列表。
        if urlsplit(response.url).path in (
            "/papi/v1/um/openOrders",
            "/papi/v1/um/algo/openAlgoOrders",
            "/papi/v1/um/positionRisk",
        ) and (
            response.status_code != 200
            or not response.content.lstrip().startswith(b"[")
        ):
            raise ValueError("币安挂单或持仓查询未返回有效数组")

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
        async with self._semaphore:
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.diagnostics.invoke, method, *args, **kwargs),
                    self.API_TIMEOUT_SECONDS,
                )
            except NetworkError:
                # SDK 会把完整请求地址带入网络异常，不能向日志传播。
                raise NetworkError("币安网络请求失败") from None
            return self.unwrap(result)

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
        dispatched = False
        expired = False

        async def allowed():
            nonlocal dispatched
            if expired or sending.cancelling() or not dispatch.allowed_to_send():
                raise DispatchExpired
            # 授权和撤销都由事件循环决定。授权后即便没有响应，也不能推断未成交。
            dispatched = True
            return self.clock.read()

        def authorize():
            try:
                return asyncio.run_coroutine_threadsafe(allowed(), loop).result(
                    timeout=1
                )
            except Exception as error:
                raise DispatchExpired from error

        attempt.authorize = authorize
        try:
            return await self.call(method, **kwargs)
        except (TimeoutError, asyncio.CancelledError) as error:
            if not dispatched:
                raise DispatchExpired from error
            raise
        finally:
            expired = True

    async def _signed(
        self, method, *, submit=False, dispatch: OrderDispatch | None = None, **kwargs
    ):
        await self.clock.sync()
        attempt = _SigningAttempt(self.clock.generation)
        try:
            with self._signing.attempt.set(attempt):
                if dispatch is not None:
                    return await self._checked_submit(
                        method,
                        attempt,
                        dispatch,
                        recv_window=self.RECV_WINDOW_MS,
                        **kwargs,
                    )
                return await self.call(
                    method, recv_window=self.RECV_WINDOW_MS, **kwargs
                )
        except BadRequestError as error:
            if error_code(error) != -1021:
                raise
            _logger.warning(
                "币安签名时间被拒 stage=%s code=-1021",
                getattr(method, "__name__", "papi"),
            )
            if dispatch is not None and dispatch.retry:
                raise
            if not await self.clock.sync(rejected=attempt.generation):
                raise
            if submit:
                raise ClockRejection from None
            try:
                return await self.call(
                    method, recv_window=self.RECV_WINDOW_MS, **kwargs
                )
            except BadRequestError as retry_error:
                if (
                    method == self.papi_client.rest_api.query_um_order
                    and error_code(retry_error) == -2013
                ):
                    # 时间错误已打断连续查无证据，本次不能据此解除原单。
                    raise error from None
                raise

    async def change_leverage(self, symbol, leverage):
        return await self._signed(
            self.papi_client.rest_api.change_um_initial_leverage,
            symbol=symbol,
            leverage=leverage,
        )

    async def account(self):
        info = await self._signed(self.papi_client.rest_api.account_information)
        return {
            "available": float(info.get("totalAvailableBalance", 0) or 0),
            "equity": float(info.get("accountEquity", 0) or 0),
            "maintenance": float(info.get("accountMaintMargin", 0) or 0),
        }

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
            try:
                size = Decimal(str(raw))
            except InvalidOperation:
                unverified.add(code)
                continue
            if size.is_zero():
                continue
            if (
                side == "BOTH"
                or not size.is_finite()
                or not 0 < abs(float(size)) < math.inf
            ):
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
