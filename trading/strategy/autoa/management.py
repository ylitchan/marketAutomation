import math

from trading.domain.decision import Decision, DecisionInputs
from trading.domain.order import ActionKind, AshareIntent
from trading.domain.position import AsharePosition, StrategyTag, VolumeStop
from trading.domain.state import StatePatch
from trading.strategy.autoa.observation import (
    VOLUME_CHEB_REQUIRED_HISTORY,
    update_stock_observation,
)
from trading.strategy.protection import (
    DCA_TP_ATR_RATIO,
    TAKE_PROFIT_ATR_FACTOR,
    first_profit_distance,
    rail_prices,
)

TAKE_PROFIT_DECAY = 0.001


def manage_stock(symbol, bars, state, context, calculate_atr):
    held: AsharePosition = state.positions[symbol]
    obs = state.observations.get(symbol)
    observations = ()
    positions = ()
    if obs:
        obs, _ = update_stock_observation(obs, bars)
        observations = ((symbol, obs),)
    day = context.trading_day
    if (
        day <= held.date
        or day < held.inventory.last_buy_date
        or len(bars) < VOLUME_CHEB_REQUIRED_HISTORY
    ):
        return Decision(StatePatch(observations=observations))
    n = StrategyTag.N in held.strategy
    atr = calculate_atr(bars)
    inputs = DecisionInputs(atr, exit_only=context.exit_only)
    if n or not math.isfinite(atr) or atr <= 0:
        target = bars.midprice + atr * TAKE_PROFIT_ATR_FACTOR
    else:
        sign = held.stop_atr_sign or -1
        target, rail = rail_prices(bars.midprice, 1, atr, sign)
        if rail > held.stop_loss or held.stop_atr_sign is None:
            held = held.model_copy(
                update={
                    "stop_atr_sign": sign,
                    "stop_loss": max(held.stop_loss, rail),
                    "close_reason": "移动止损(轨道)"
                    if rail > held.stop_loss
                    else held.close_reason,
                }
            )
            positions = ((symbol, held),)
    reason = None
    gap = held.take_profit - held.entry_price
    hit_target = bars.price >= held.take_profit
    if bars.price <= held.stop_loss and not (n and hit_target):
        reason = held.close_reason or "初始止损"
    elif hit_target:
        reason = "止盈"
    elif (
        gap > 0
        and bars.price > held.entry_price
        and math.nextafter(bars.price, math.inf)
        >= held.entry_price + first_profit_distance(held.entry_price, gap, atr)
    ):
        reason = "首次止盈"
    elif (
        not n
        and isinstance(held.guard, VolumeStop)
        and 0 < bars.volumes[-2] <= held.guard.volume
    ):
        reason = "成交量止损"

    intent = None
    if reason:
        if held.inventory.sellable(day):
            intent = AshareIntent(
                ActionKind.CLOSE,
                symbol,
                held,
                bars.price,
                atr,
                trading_day=day,
                exit_reason=reason,
            )
    elif not context.exit_only:
        if atr > 0 and held.entry_price > 0 and bars.price < held.entry_price - atr:
            intent = AshareIntent(
                ActionKind.ADD, symbol, held, bars.price, atr, trading_day=day
            )
        else:
            target = min(held.take_profit - gap * TAKE_PROFIT_DECAY, target)
            if count := held.dca_count:
                target = min(target, held.entry_price + atr * DCA_TP_ATR_RATIO**count)
            held = held.model_copy(
                update={"take_profit": max(target, held.entry_price)}
            )
            positions = ((symbol, held),)
    return Decision(
        StatePatch(positions=positions, observations=observations),
        intent,
        inputs=inputs,
    )


def stock_after_add(intent: AshareIntent, result):
    held = intent.position
    average = (
        result.average_price if result.average_price is not None else held.entry_price
    )
    target = min(
        held.take_profit,
        average + intent.atr * DCA_TP_ATR_RATIO ** (held.dca_count + 1),
    )
    return held.model_copy(
        update={
            "inventory": held.inventory.add_lot(intent.trading_day),
            "entry_price": average,
            "take_profit": target,
            "strategy": (*held.strategy, StrategyTag.DCA),
        }
    )
