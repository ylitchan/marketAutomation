import math

from trading.domain.decision import Decision, DecisionInputs
from trading.domain.order import ActionKind, AshareIntent
from trading.domain.position import (
    AshareInventory,
    AsharePosition,
    StrategyTag,
    VolumeStop,
)
from trading.domain.state import StatePatch
from trading.strategy import protection
from trading.strategy.autoa import observation


def stock_entry(symbol, bars, state, context, calculate_atr):
    obs = state.observations.get(symbol)
    if obs is None:
        return Decision()
    obs, bz = observation.update_stock_observation(obs, bars)
    patch = StatePatch(observations=((symbol, obs),))
    if (
        len(bars) < observation.VOLUME_CHEB_REQUIRED_HISTORY
        or bars.price <= bars.opens[-1]
    ):
        return Decision(patch)
    n = (
        not bz
        and StrategyTag.BZ in obs.strategy
        and obs.bz_reference_high is not None
        and obs.bz_reference_high > 0
        and bars.lows[-2] < obs.bz_reference_high
        and bars.opens[-1] > bars.highs[-2]
    )
    if not (bz or n):
        return Decision(patch)
    atr = calculate_atr(bars)
    if not (math.isfinite(atr) and atr > 0):
        return Decision(patch)
    if n and StrategyTag.N not in obs.strategy:
        obs = obs.model_copy(update={"strategy": (*obs.strategy, StrategyTag.N)})
    sample = bars.volumes[observation.VOLUME_CHEB_SAMPLE]
    if StrategyTag.N in obs.strategy:
        target = bars.midprice + atr * protection.TAKE_PROFIT_ATR_FACTOR
        stop, sign = obs.price, None
    else:
        target, stop, sign = protection.initial_rails(bars, 1, atr)
    day = context.trading_day
    held = AsharePosition(
        take_profit=target,
        stop_loss=stop,
        stop_atr_sign=sign,
        inventory=AshareInventory.initial(day),
        entry_price=bars.price,
        name=obs.name,
        date=day,
        strategy=obs.strategy,
        guard=VolumeStop(volume=float(sum(sample) / len(sample))),
    )
    intent = AshareIntent(
        ActionKind.OPEN,
        symbol,
        held,
        bars.price,
        atr,
        trading_day=day,
        observation=obs,
        signal_return=protection.signal_return(bars.price, target),
    )
    return Decision(patch, intent, inputs=DecisionInputs(atr))
