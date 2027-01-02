"""两个市场共用的开仓选轨与价格边界，保留严格穿越条件。"""

import math

from trading.domain.position import OIStop, PositionSide

TAKE_PROFIT_ATR_FACTOR = 3.0
STOP_LOSS_ATR_FACTOR = 1.0
ATR_TRIGGER_CAP_RATIO = 0.05
MIN_ATR_TRIGGER = 1e-8
TARGET_PROFIT_DIVISOR = 3.0
DCA_TP_ATR_RATIO = 0.5


def oi_stop_enabled(held):
    return (
        held.position_side == PositionSide.LONG
        and isinstance(held.guard, OIStop)
        and math.isfinite(held.guard.open_interest)
        and held.guard.open_interest > 0
    )


def price_stop_hit(held, price):
    stop = held.stop_loss
    return stop > 0 and (
        price <= stop if held.position_side == PositionSide.LONG else price >= stop
    )


def crosses_add_threshold(side, price, entry, atr):
    return price < entry - atr if side == PositionSide.LONG else price > entry + atr


def initial_rails(bars, direction, atr):
    mid = bars.midprice
    tight_rail = mid + direction * atr * STOP_LOSS_ATR_FACTOR
    breakout = bars.price > tight_rail if direction == 1 else bars.price < tight_rail
    sign = direction if breakout else -direction
    target, stop = rail_prices(mid, direction, atr, sign)
    return target, stop, sign


def rail_prices(mid, direction, atr, stop_sign):
    return (
        mid + direction * atr * TAKE_PROFIT_ATR_FACTOR,
        mid + stop_sign * atr * STOP_LOSS_ATR_FACTOR,
    )


def signal_return(price: float, target: float) -> float:
    return abs(target - price) / price if price > 0 else 0.0


def first_profit_distance(entry_price, take_profit_gap, atr_value):
    atr_trigger = max(
        min(atr_value, entry_price * ATR_TRIGGER_CAP_RATIO),
        MIN_ATR_TRIGGER,
    )
    return min(take_profit_gap / TARGET_PROFIT_DIVISOR, atr_trigger)


def target_after_add(held, entry, atr, count):
    distance = atr * DCA_TP_ATR_RATIO**count
    if held.position_side == PositionSide.LONG:
        return min(held.take_profit, entry + distance)
    return max(held.take_profit, entry - distance)


def decay_target(held, atr, rail, decay):
    entry = held.entry_price
    is_long = held.position_side == PositionSide.LONG
    tighten, clamp = (min, max) if is_long else (max, min)
    target = tighten(held.take_profit - decay, rail)
    if count := held.dca_count:
        distance = atr * DCA_TP_ATR_RATIO**count
        target = tighten(target, entry + distance if is_long else entry - distance)
    return held.model_copy(update={"take_profit": clamp(target, entry)})
