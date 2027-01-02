import math

from trading.domain.decision import Decision, DecisionInputs
from trading.domain.order import ActionKind, AshareIntent
from trading.domain.position import AsharePosition, StrategyTag, VolumeStop
from trading.domain.state import StatePatch
from trading.strategy import protection
from trading.strategy.autoa import observation

TAKE_PROFIT_DECAY = 0.001


def manage_stock(symbol, bars, state, context, calculate_atr):
    held: AsharePosition = state.positions[symbol]
    obs = state.observations.get(symbol)
    observations = ()
    if obs:
        obs, _ = observation.update_stock_observation(obs, bars)
        observations = ((symbol, obs),)
    day = context.trading_day
    if (
        day <= held.date
        or day < held.inventory.last_buy_date
        or len(bars) < observation.VOLUME_CHEB_REQUIRED_HISTORY
    ):
        return Decision(StatePatch(observations=observations))
    n = StrategyTag.N in held.strategy
    atr = calculate_atr(bars)
    inputs = DecisionInputs(atr, exit_only=context.exit_only)
    if n or not math.isfinite(atr) or atr <= 0:
        target = bars.midprice + atr * protection.TAKE_PROFIT_ATR_FACTOR
    else:
        sign = held.stop_atr_sign or -1
        target, rail = protection.rail_prices(bars.midprice, 1, atr, sign)
        tightened = rail > held.stop_loss
        if tightened or held.stop_atr_sign is None:
            held = held.model_copy(
                update={
                    "stop_atr_sign": sign,
                    "stop_loss": max(held.stop_loss, rail),
                    "close_reason": "移动止损(轨道)"
                    if tightened
                    else held.close_reason,
                }
            )
    reason = ""
    entry = held.entry_price
    gap = held.take_profit - entry
    hit_target = bars.price >= held.take_profit
    if bars.price <= held.stop_loss and not (n and hit_target):
        reason = held.close_reason or "初始止损"
    elif hit_target:
        reason = "止盈"
    elif (
        gap > 0
        and bars.price > entry
        and math.nextafter(bars.price, math.inf)
        >= entry + protection.first_profit_distance(entry, gap, atr)
    ):
        reason = "首次止盈"
    elif (
        not n
        and isinstance(held.guard, VolumeStop)
        and 0 < bars.volumes[-2] <= held.guard.volume
    ):
        reason = "成交量止损"

    action = None
    if reason:
        if held.inventory.sellable(day):
            action = ActionKind.CLOSE
    elif not context.exit_only:
        if atr > 0 and entry > 0 and bars.price < entry - atr:
            action = ActionKind.ADD
        else:
            held = protection.decay_target(held, atr, target, gap * TAKE_PROFIT_DECAY)

    intent = None
    if action is not None:
        intent = AshareIntent(
            action, symbol, held, bars.price, atr, trading_day=day, exit_reason=reason
        )
    positions = () if held is state.positions[symbol] else ((symbol, held),)
    patch = StatePatch(positions=positions, observations=observations)
    return Decision(patch, intent, inputs=inputs)


def stock_after_add(intent: AshareIntent, result):
    held = intent.position
    average = (
        result.average_price if result.average_price is not None else held.entry_price
    )
    target = protection.target_after_add(held, average, intent.atr, held.dca_count + 1)
    return held.model_copy(
        update={
            "inventory": held.inventory.add_lot(intent.trading_day),
            "entry_price": average,
            "take_profit": target,
            "strategy": (*held.strategy, StrategyTag.DCA),
        }
    )
