"""币安时间戳、行情和账户响应转换。"""

from trading.domain.market import MarketBars, OIReading
from trading.domain.numbers import positive_number
from trading.domain.state import VerifiedHolding


def error_code(error) -> int | None:
    code = getattr(error, "status_code", None)
    return code if type(code) is int else None


def binance_bars(rows, *, quote_ms=None):
    return MarketBars(
        *(tuple(float(r[i]) for r in rows) for i in range(6)), quote_ms=quote_ms
    )


def bar_timestamp_ms(item):
    """统一成毫秒时间戳；缺失返回None"""
    raw = item.get("timestamp")
    if raw is None:
        return None
    timestamp_ms = int(float(raw))
    if timestamp_ms < 10**12:  # 容错：秒级时间戳换算成毫秒
        timestamp_ms *= 1000
    return timestamp_ms


def oi_reading(value, row):
    try:
        timestamp = bar_timestamp_ms(row)
    except ValueError, OverflowError, TypeError:
        timestamp = None
    return OIReading(value, timestamp)


def verified_holding(row):
    try:
        quantity = abs(float(row["positionAmt"]))
    except KeyError, ValueError, TypeError, OverflowError:
        quantity = None
    return VerifiedHolding(
        entry_price=positive_number(row.get("entryPrice")),
        quantity=positive_number(quantity),
    )
