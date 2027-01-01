import json
import logging
import os
import re
import threading
import time
from collections import Counter
from functools import wraps
from logging.handlers import RotatingFileHandler
from types import MappingProxyType
from urllib.parse import parse_qs, urlsplit

from trading.clock import market_time
from trading.config import BINANCE_REQUEST_LOG
from trading.markets.scope import request_scope


class BinanceRequestDiagnostics:
    """临时请求观测：只记白名单标签和数值，绝不改变请求/重试/交易行为。"""

    ENDPOINTS = MappingProxyType(
        {
            "/fapi/v1/time": "server_time",
            "/fapi/v1/klines": "klines",
            "/futures/data/openInterestHist": "oi",
            "/futures/data/globalLongShortAccountRatio": "lsr",
            "/fapi/v1/premiumIndex": "mark_price",
            "/fapi/v1/exchangeInfo": "exchange_info",
            "/papi/v1/account": "account",
            "/papi/v1/um/positionRisk": "positions",
            "/papi/v1/um/leverage": "leverage",
            "/papi/v1/um/order": "order",
            "/papi/v1/um/openOrders": "open_orders",
            "/papi/v1/um/algo/openAlgoOrders": "open_algo_orders",
        }
    )
    PERIODS = frozenset(("5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"))
    SCOPES = frozenset(("held", "observed", "unobserved", "pending", "other"))

    def __init__(self, *, logger=None):
        self.logger = logger
        if logger is None:
            self.logger = logging.getLogger("BinanceRequests")
            if not self.logger.handlers:
                handler = RotatingFileHandler(
                    BINANCE_REQUEST_LOG,
                    maxBytes=5 * 1024 * 1024,
                    backupCount=2,
                    encoding="utf-8",
                    delay=True,
                )
                handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
                self.logger.addHandler(handler)
                self.logger.setLevel(logging.INFO)
                self.logger.propagate = False
        self._lock = threading.Lock()
        self._buckets = {}
        self._headers = {}
        self._last_report = time.monotonic()
        self._started_at = self._last_report
        self._last_limit = {}
        self._local = threading.local()
        self._sessions = set()

    def _prune(self, now):
        cutoff = int(now) - 300
        for second in tuple(self._buckets):
            if second <= cutoff:
                del self._buckets[second]
        for key, (timestamp, _) in tuple(self._headers.items()):
            if timestamp <= now - 300:
                del self._headers[key]

    def note(self, kind, endpoint, period="", detail=""):
        try:
            scope = request_scope.get()
            if scope not in self.SCOPES:
                scope = "other"
            key = ":".join((kind, endpoint, period, scope, detail))
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                self._buckets.setdefault(int(now), Counter())[key] += 1
        except Exception:
            pass  # 诊断故障不能改变业务结果。

    def snapshot(self):
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            minute, five = Counter(), Counter()
            for second, counts in self._buckets.items():
                five.update(counts)
                if second > int(now) - 60:
                    minute.update(counts)
            return {
                "pid": os.getpid(),
                "time": market_time().isoformat(),
                "observed_seconds": round(max(0, now - self._started_at), 1),
                "http_1m": sum(v for k, v in minute.items() if k.startswith("http:")),
                "http_5m": sum(v for k, v in five.items() if k.startswith("http:")),
                "sdk_calls_5m": sum(v for k, v in five.items() if k.startswith("sdk:")),
                "extra_sends_5m": sum(
                    v for k, v in five.items() if k.startswith("extra_send:")
                ),
                "events_1m": dict(minute),
                "events_5m": dict(five),
                "server_headers": {
                    k: {"value": v, "age_seconds": round(now - t, 1)}
                    for k, (t, v) in self._headers.items()
                },
            }

    def report(self, *, limit=None, force=False):
        try:
            with self._lock:
                now = time.monotonic()
                status = limit["http_status"] if limit else None
                last_limit = self._last_limit.get(status)
                first_limit = limit is not None and (
                    last_limit is None or now - last_limit >= 300
                )
                if not force and not first_limit and now - self._last_report < 60:
                    return
                if first_limit:
                    self._last_limit[status] = now
                self._last_report = now
            payload = self.snapshot()
            payload["event"] = "rate_limit" if first_limit else "minute_summary"
            if limit is not None:
                payload["trigger"] = limit
            self.logger.info(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        except Exception:
            try:
                logging.getLogger("AutoTrade").warning(
                    "币安诊断汇总记录失败，交易流程继续"
                )
            except Exception:
                pass

    def invoke(self, method, *args, **kwargs):
        previous = getattr(self._local, "attempts", None)
        self._local.attempts = 0
        self.note("sdk", "call")
        try:
            return method(*args, **kwargs)
        finally:
            self._local.attempts = previous
            self.report()

    def attach(self, session, service):
        if id(session) in self._sessions:
            return
        self._sessions.add(id(session))
        original = session.send

        @wraps(original)
        def send(request, **kwargs):
            endpoint, period, symbol = "other", "", ""
            method = (
                request.method
                if request.method in ("GET", "POST", "PUT", "DELETE", "HEAD")
                else "OTHER"
            )
            try:
                url = urlsplit(request.url)
                endpoint = self.ENDPOINTS.get(url.path, "other")
                parameters = parse_qs(url.query)
                value = parameters.get("period", parameters.get("interval", [""]))[0]
                period = value if value in self.PERIODS else ""
                value = parameters.get("symbol", [""])[0]
                symbol = value if re.fullmatch(r"[A-Z0-9_]{1,40}", value) else ""
                attempt = getattr(self._local, "attempts", None)
                if attempt is not None:
                    self._local.attempts = attempt + 1
                    if attempt:
                        self.note("extra_send", endpoint, period, service)
                self.note("http", endpoint, period, service + "/" + method)
            except Exception:
                pass
            try:
                response = original(request, **kwargs)
            except Exception:
                self.note("network_error", endpoint, period, service)
                self.report()
                raise
            try:
                status = int(response.status_code)
                self.note(
                    "status",
                    endpoint,
                    period,
                    str(status) if 100 <= status <= 599 else "other",
                )
                selected = {}
                for key, value in response.headers.items():
                    key = key.lower()
                    if re.fullmatch(
                        r"(?:x-mbx|x-sapi)-used-(?:weight|ip-weight)(?:-\d+[smhd])?|x-mbx-order-count-\d+[smhd]|retry-after",
                        key,
                    ):
                        if re.fullmatch(r"\d{1,16}", str(value)):
                            selected[key] = int(value)
                with self._lock:
                    for key, value in selected.items():
                        self._headers[service + "/" + key] = (time.monotonic(), value)
                trigger = {
                    "service": service,
                    "endpoint": endpoint,
                    "period": period,
                    "symbol": symbol,
                    "http_status": status,
                    "headers": selected,
                }
                self.report(limit=trigger if status in (429, 418) else None)
            except Exception:
                pass
            return response

        session.send = send
