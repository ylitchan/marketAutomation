"""标的扫描与异步请求共用的诊断标签。"""

from contextvars import ContextVar

request_scope = ContextVar("binance_request_scope", default="other")
