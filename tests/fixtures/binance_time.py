import asyncio
import hashlib
import hmac
import json
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import requests
from binance_common.configuration import ConfigurationRestAPI
from binance_sdk_derivatives_trading_portfolio_margin.derivatives_trading_portfolio_margin import (
    DerivativesTradingPortfolioMargin,
)
from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
)

from tests.fixtures.history import BN, NOW, HistoryCase, held
from trading.domain.market import OIReading
from trading.domain.observation import Observation
from trading.domain.state import StatePatch
from trading.markets.binance.data import BinanceMarketData
from trading.markets.binance.executor import BinanceExecutor
from trading.markets.binance.gateway import BinanceGateway
from trading.strategy.autobn.strategy import AUTOBN

OFFLINE = "offline"
TIME = "/fapi/v1/time"
POSITIONS = "/papi/v1/um/positionRisk"
ORDER = "/papi/v1/um/order"
ACCOUNT = "/papi/v1/account"
LEVERAGE = "/papi/v1/um/leverage"
MARK = "/fapi/v1/premiumIndex"
DAY = 86_400_000


class Exchange(requests.adapters.BaseAdapter):
    def __init__(self, case):
        self.case = case
        self.server = int(NOW.timestamp() * 1000) + 10000
        self.drift = 1600
        self.positions = [
            {
                "symbol": BN,
                "positionSide": "LONG",
                "positionAmt": "2",
                "entryPrice": "100",
            }
        ]
        self.calls = []
        self.signed = []
        self.orders = []
        self.answers = {}
        self.filled = None
        self.mark = 100
        self.errors = []

    def close(self):
        pass

    def send(self, request, **kwargs):
        try:
            return self.respond(request)
        except AssertionError as error:
            self.errors.append(str(error))
            raise

    def respond(self, request):
        url = urlsplit(request.url)
        path, method = url.path, request.method
        key = method, path
        self.calls.append(key)
        params = parse_qs(url.query)
        if path == TIME:
            self.case.assertFalse(params or request.headers.get("X-MBX-APIKEY"))
        if path.startswith("/papi/"):
            unsigned, sig = url.query.rsplit("&signature=", 1)
            self.case.assertEqual(
                hmac.new(
                    OFFLINE.encode(), unsigned.encode(), hashlib.sha256
                ).hexdigest(),
                sig,
            )
            self.case.assertEqual(len(params["timestamp"]), 1)
            self.case.assertFalse(request.body)
            self.signed.append((path, params))
        if key == ("POST", ORDER):
            self.orders.append(params)
            pending = self.case.state.pending_order(BN)
            self.case.assertEqual(params["newClientOrderId"], [pending.client_order_id])
            self.case.assertEqual(float(params["quantity"][0]), pending.quantity)
            self.case.assertIn(
                pending.client_order_id.encode(),
                Path(self.case.state.journal.filename).read_bytes(),
            )
        if self.answers.get(key):
            answer = self.answers[key].pop(0)
            if callable(answer):
                answer = answer()
            if isinstance(answer, Exception):
                raise answer
            if answer is not None:
                return self.response(request, *answer)
        if path == TIME:
            return self.response(request, 200, {"serverTime": self.server})
        if path.startswith("/papi/"):
            delta = int(params["timestamp"][0]) - self.server
            if delta >= 1000 or -delta > int(params.get("recvWindow", ["5000"])[0]):
                return self.response(request, 400, {"code": -1021, "msg": "clock"})
        if path == POSITIONS:
            body = self.positions
        elif key == ("POST", ORDER):
            body = self.fill()
        elif key == ("GET", ORDER):
            self.case.assertEqual(
                params["origClientOrderId"], self.orders[0]["newClientOrderId"]
            )
            body = self.filled or {"status": "NEW"}
        elif path == ACCOUNT:
            body = {
                "totalAvailableBalance": "1000",
                "accountEquity": "1000",
                "accountMaintMargin": "1",
            }
        elif path == LEVERAGE:
            body = {"leverage": 5}
        elif path == MARK:
            body = {"symbol": BN, "markPrice": str(self.mark)}
        elif path.endswith(("/openOrders", "/openAlgoOrders")):
            body = []
        else:
            raise AssertionError(key)
        return self.response(request, 200, body)

    def fill(self):
        params = self.orders[-1]
        self.filled = {
            "status": "FILLED",
            "executedQty": params["quantity"][0],
            "origQty": params["quantity"][0],
            "avgPrice": "85",
            "orderId": 42,
            "symbol": BN,
            **{k: params[k][0] for k in ("side", "positionSide")},
            "clientOrderId": params["newClientOrderId"][0],
        }
        self.positions = []
        return self.filled

    @staticmethod
    def response(request, status, body):
        response = requests.Response()
        response.status_code = status
        response.request, response.url = request, request.url
        response._content = json.dumps(body).encode()
        response.headers["Content-Type"] = "application/json"
        return response


REJECT = 400, {"code": -1021, "msg": "timestamp"}
MISSING = 400, {"code": -2013, "msg": "missing"}


class BinanceTimeCase(HistoryCase):
    def setUp(self):
        super().setUp()
        self.exchange = Exchange(self)
        self.enterContext(
            patch.object(
                requests.adapters.HTTPAdapter,
                "send",
                side_effect=AssertionError("unexpected network adapter"),
            )
        )
        self.addCleanup(lambda: self.assertEqual(self.exchange.errors, []))
        self.enterContext(
            patch.object(
                time,
                "time",
                side_effect=lambda: (self.exchange.server + self.exchange.drift) / 1000,
            )
        )
        self.connect()
        self.seed(held(stop_loss=91))
        self.state.save()

    def connect(self):
        market = DerivativesTradingUsdsFutures(
            config_rest_api=ConfigurationRestAPI(retries=0)
        )
        account = DerivativesTradingPortfolioMargin(
            config_rest_api=ConfigurationRestAPI(
                api_key=OFFLINE, api_secret=OFFLINE, retries=0
            )
        )
        for client in (market, account):
            session = client.rest_api._session
            self.addCleanup(session.close)
            session.trust_env = False
            session.mount("https://", self.exchange)
            session.mount("http://", self.exchange)
        self.gateway = BinanceGateway(market_client=market, papi_client=account)
        self.gateway.diagnostics.report = Mock()
        self.data = BinanceMarketData(self.gateway, Mock())
        self.engine.strategy = AUTOBN(self.data)
        self.engine.scanner.strategy = self.engine.strategy
        self.engine.executor = BinanceExecutor(self.gateway, self.data, Mock())
        self.data.cache.symbols_info[BN] = {"quantityPrecision": Decimal("0.001")}
        self.data.cache.universe = (BN,)
        self.data._slot_deadline = time.monotonic() + 55
        self.data._slot_symbols = {BN}
        self.data._slot_events = {BN: asyncio.Event()}
        self.data._stream = Mock(subscribe_batch=AsyncMock())
        self.data._connection_generation = 1
        self.data._active_generation = 1
        self.data._subscribed_at_ns = {BN: time.monotonic_ns() - 15_000_000_000}
        start = self.exchange.server // DAY * DAY
        self.data.cache.kline_history[BN] = tuple(
            (start - i * DAY, 100, 105, 95, 100, 30) for i in range(29, 0, -1)
        )
        self.tick()

    def tick(self, price=85):
        self.data._latest_klines[BN] = (
            self.exchange.server,
            (self.exchange.server // DAY * DAY, 100, 105, 84, price, 5),
        )

    async def stop(self):
        outcome = await self.process()
        await self.flush()
        self.assertEqual(self.rows("market")[0]["intent"], "CLOSE")
        return outcome

    def assert_closed(self, count):
        self.assertEqual(len(self.exchange.orders), count)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.state.pending_symbols())
        [trade] = self.rows("trades")
        self.assertEqual(trade["action"], "CLOSE")
        for p in self.exchange.orders:
            self.assertEqual(p["newClientOrderId"], [trade["execution_id"]])
            self.assertEqual(
                (p["symbol"], p["side"], p["positionSide"], p["quantity"]),
                ([BN], ["SELL"], ["LONG"], ["2.0"]),
            )
        self.notifications.send.assert_awaited_once()

    def assert_rejected(self, count):
        self.assertEqual(len(self.exchange.orders), count)
        self.assertIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.state.pending_symbols())
        self.assertFalse(self.rows("trades"))
        self.notifications.send.assert_not_awaited()

    def day_bar(self):
        start = self.exchange.server // DAY * DAY
        bar = {
            "t": start,
            "T": start + DAY - 1,
            "s": BN,
            "i": "1d",
            "x": False,
            "o": "100",
            "h": "101",
            "l": "85",
            "c": "85",
            "v": "42",
        }
        return bar

    def reverse_observation(self, value, *, stale):
        obs = Observation(
            name=BN,
            strategy=("BD",),
            price=102,
            timestamp=NOW.timestamp() - 100,
            side="SELL",
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        self.data.bd_oi_windows = AsyncMock(
            return_value=(
                OIReading(
                    value,
                    self.exchange.server // 300000 * 300000 - (300000 if stale else 0),
                ),
                (100,),
            )
        )
        self.data.basis_rate = AsyncMock(return_value=0.0)
