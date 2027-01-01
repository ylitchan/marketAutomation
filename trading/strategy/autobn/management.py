"""只根据现有量价和已确认的账户成本计算持仓变化。"""

from typing import Literal

from trading.domain.position import PendingCost, Position, PositionSide, StrategyTag
from trading.strategy.protection import (
    ATR_TRIGGER_CAP_RATIO,
    DCA_TP_ATR_RATIO,
    first_profit_distance,
    rail_prices,
)

TAKE_PROFIT_DECAY_PER_MINUTE = 0.0001


def tightened_stop(held, price, rail, *, protect):
    is_long = held.position_side == PositionSide.LONG
    tighten = max if is_long else min
    stop = held.stop_loss
    if rail is not None:
        stop = tighten(stop, rail) if stop > 0 else rail
    if (
        protect
        and held.pending_cost is None
        and (price > held.entry_price if is_long else price < held.entry_price)
    ):
        midpoint = (held.entry_price + price) / 2
        stop = tighten(stop, midpoint) if stop > 0 else midpoint
    return stop


def resume_holding(held, entry):
    if entry is not None:
        return with_account_entry(held, entry)
    return held.awaiting_cost()


def with_account_entry(held, entry):
    pending = held.pending_cost
    held = held.model_copy(update={"entry_price": entry, "pending_cost": None})
    if pending is None:
        return held
    if pending.add_atr is not None:
        distance = pending.add_atr * DCA_TP_ATR_RATIO**held.dca_count
        target = (
            min(held.take_profit, entry + distance)
            if held.position_side == PositionSide.LONG
            else max(held.take_profit, entry - distance)
        )
        return held.model_copy(update={"take_profit": target})
    if pending.first_profit_price is not None:
        stop = tightened_stop(held, pending.first_profit_price, None, protect=True)
        return held.model_copy(update={"stop_loss": stop})
    return held


def position_after_add(intent, result):
    pending = (
        None if result.remaining_quantity == 0 else PendingCost(add_atr=intent.atr)
    )
    held = intent.position.model_copy(
        update={
            "strategy": (*intent.position.strategy, StrategyTag.DCA),
            "pending_cost": pending,
        }
    )
    if result.average_price is None:
        return held
    return with_account_entry(held, result.average_price)


def position_after_take_profit(intent, result):
    held = intent.position
    direction = 1 if held.position_side == PositionSide.LONG else -1
    target, stop = held.take_profit, held.stop_loss
    if intent.take_profit_stage == "first":
        distance = min(intent.atr, intent.price * ATR_TRIGGER_CAP_RATIO)
        target = intent.price + direction * distance
    elif intent.atr > 0:
        # 保留原有重建有效性检查，不用信号价重置持仓止损。
        candidate, boundary = rail_prices(
            intent.price, direction, intent.atr, -direction
        )
        if candidate > 0 and boundary > 0:
            target = candidate
    pending = held.pending_cost
    if held.tp_count == 0 and intent.take_profit_stage is not None:
        if pending is None:
            stop = tightened_stop(held, intent.price, None, protect=True)
        else:
            pending = PendingCost(first_profit_price=intent.price)
    elif pending is not None and intent.take_profit_stage is not None:
        pending = pending.model_copy(update={"add_atr": None})
    return held.model_copy(
        update={
            "pending_cost": pending,
            "take_profit": target,
            "stop_loss": stop,
            "tp_count": held.tp_count + (intent.take_profit_stage is not None),
        }
    )


def profit_stage(
    held: Position, price: float, atr: float, direction: int
) -> Literal["first", "regular"] | None:
    is_long = direction == 1
    tp = price >= held.take_profit if is_long else price <= held.take_profit
    first = False
    if held.tp_count < 1 and held.pending_cost is not None:
        first = tp
    elif held.tp_count < 1:
        first_distance = first_profit_distance(
            held.entry_price,
            (held.take_profit - held.entry_price) * direction,
            atr,
        )
        first = (
            first_distance > 0
            and (price - held.entry_price) * direction >= first_distance
        ) or (is_long and tp)
    if first:
        return "first"
    return "regular" if tp else None


def decay_target(held: Position, direction: int, atr: float, target: float) -> Position:
    is_long = direction == 1
    gap = (held.take_profit - held.entry_price) * direction
    decay = gap * TAKE_PROFIT_DECAY_PER_MINUTE * (1 + held.tp_count)
    candidates = [held.take_profit - direction * decay, target]
    if count := held.dca_count:
        candidates.append(held.entry_price + direction * atr * DCA_TP_ATR_RATIO**count)
    target = (
        max(min(candidates), held.entry_price)
        if is_long
        else min(max(candidates), held.entry_price)
    )
    return held.model_copy(update={"take_profit": target})
