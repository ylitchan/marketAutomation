"""币安时间戳、行情和账户响应转换。"""

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from trading.domain.market import MarketBars, OIReading
from trading.domain.numbers import positive_number
from trading.domain.state import VerifiedHolding


def exchange_decimal(raw) -> Decimal | None:
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        return None
    return (
        value
        if value.is_finite() and (value.is_zero() or 0 < abs(float(value)) < math.inf)
        else None
    )


@dataclass(frozen=True, slots=True)
class MarketLimits:
    step: Decimal | None = None
    min_qty: Decimal = Decimal(0)
    max_qty: Decimal = Decimal("Infinity")
    min_notional: Decimal = Decimal(0)
    max_notional: Decimal = Decimal("Infinity")
    valid: bool = True
    precision: Decimal | None = None

    def on_grid(self, size):
        # Decimal 取模在整步数超过上下文精度时会抛错，不能因此中断全平。
        step = self.step or self.precision
        return not step or Fraction(size) % Fraction(step) == 0

    def original_size(self, raw):
        if not self.precision:
            return None
        size = (Fraction(str(raw)) // Fraction(self.precision)) * self.precision
        return size if self.on_grid(size) else None

    @classmethod
    def from_contracts(cls, rows, active):
        # 先按标的判重。不能增加敞口时，平仓仍须遵守所有能核实的步长和限额。
        valid = active and len(rows) == 1
        precision = Decimal(0)
        filters = []
        for row in rows:
            digits = row.get("quantityPrecision")
            if type(digits) is int and digits >= 0:
                unit = exchange_decimal(f"1e-{digits}")
                if unit:
                    precision = max(precision, unit)
            rules = row.get("filters", [])
            if isinstance(rules, list):
                filters.extend(rules)
            else:
                valid = False
        precision = precision or None
        valid = valid and precision is not None
        step = None
        min_qty = min_notional = Decimal(0)
        max_qty = max_notional = Decimal("Infinity")

        # 异常字段禁止增加敞口，退出仍使用其他可核实的规则。
        def bound(raw, default=Decimal(0)):
            nonlocal valid
            value = exchange_decimal(raw)
            if value is not None and value >= 0:
                return value
            valid = False
            return default

        for rule in filters:
            kind = rule.get("filterType") if isinstance(rule, dict) else None
            if not isinstance(kind, str) or not kind:
                valid = False
            elif kind in ("LOT_SIZE", "MARKET_LOT_SIZE"):
                if not rule.keys() & {"stepSize", "minQty", "maxQty"}:
                    valid = False
                min_qty = max(min_qty, bound(rule.get("minQty", 0)))
                if "maxQty" in rule:
                    max_qty = min(max_qty, bound(rule["maxQty"], max_qty))
                increment = bound(rule.get("stepSize", 0))
                if not increment:
                    continue
                if precision and increment < precision:
                    valid = False
                # 市价委托须同时能按数量精度表示，并满足两种数量步长。
                if previous := step or precision:
                    a, b = previous.as_integer_ratio()
                    c, d = increment.as_integer_ratio()
                    increment = Decimal(math.lcm(a, c)) / math.gcd(b, d)
                step = increment
            elif (
                kind in ("MIN_NOTIONAL", "NOTIONAL")
                and rule.get("applyToMarket") is not False
            ):
                if not rule.keys() & {"notional", "minNotional", "maxNotional"}:
                    valid = False
                if rule.get("applyMinToMarket") is not False:
                    lower = rule.get("notional", rule.get("minNotional", 0))
                    min_notional = max(min_notional, bound(lower))
                if "maxNotional" in rule and rule.get("applyMaxToMarket") is not False:
                    max_notional = min(
                        max_notional, bound(rule["maxNotional"], max_notional)
                    )
        return cls(step, min_qty, max_qty, min_notional, max_notional, valid, precision)


def error_code(error) -> int | None:
    code = getattr(error, "status_code", None)
    return code if type(code) is int else None


def daily_bar(row, start_ms: int):
    """日 K 历史和实时推送在入缓存前统一验证日期、价格和成交量。"""
    if not isinstance(row, (list, tuple)) or len(row) < 6:
        raise ValueError("日K结构无效")
    if type(row[0]) is not int or row[0] != start_ms:
        raise ValueError("日K日期无效")
    try:
        o, high, low, close, volume = map(float, row[1:6])
    except TypeError, ValueError, OverflowError:
        raise ValueError("日K数值无效") from None
    if not (
        0 < low <= o <= high < math.inf
        and low <= close <= high
        and 0 <= volume < math.inf
    ):
        raise ValueError("日K数值无效")
    return tuple(row[:6])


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
    # 兼容秒级时间戳。
    return timestamp_ms * 1000 if timestamp_ms < 10**12 else timestamp_ms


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
