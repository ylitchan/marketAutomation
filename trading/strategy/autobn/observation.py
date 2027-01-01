"""多空观察维护和同向冷却。"""

from trading.domain.observation import Observation
from trading.domain.position import OrderSide, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.strategy import indicators
from trading.strategy.autobn.entry import OI_QUERY_LIMIT

VOLUME_LOOKBACK_PERIOD = 10
BZ_OBSERVATION_TIMEOUT_SECONDS = 86400
BD_OBSERVATION_TIMEOUT_SECONDS = 7 * 86400
REOPEN_COOLDOWN_SECONDS = 86400
SHORT_OI_CHEB_THRESHOLD = 0.05
BD_VOLUME_RECENT_COUNT = 3
BD_VOLUME_LOOKBACK_COUNT = 10
BD_OI_LOOKBACK_COUNT = 10
BD_OI_RECENT_COUNT = 3


def after_flat(obs, position, now):
    side = (
        OrderSide.BUY if position.position_side == PositionSide.LONG else OrderSide.SELL
    )
    if obs is None or obs.side != side:
        return obs
    if StrategyTag.BD in position.strategy:
        return None
    return obs.model_copy(
        update={"earliest_open_timestamp": now.timestamp() + REOPEN_COOLDOWN_SECONDS}
    )


def inherit_cooldown(new, previous):
    if previous is None or previous.side != new.side:
        return new
    return new.model_copy(
        update={"earliest_open_timestamp": previous.earliest_open_timestamp}
    )


async def evaluate_bd_observation(
    data,
    symbol,
    kline_close,
    kline_volume,
    dtn,
    *,
    refresh_needed=False,
):
    """返回（首次入池，刷新已有BD）；行情和OI各只评估一次。"""
    if kline_close[-1] < max(kline_close[:-1]):
        data.note_bd_filter(False)
        return False, False

    volume_peak = max(kline_volume)
    if max(kline_volume[-BD_VOLUME_RECENT_COUNT:]) >= volume_peak:
        data.note_bd_filter(False)
        return False, False

    initial_market_match = (
        max(kline_volume[-BD_VOLUME_LOOKBACK_COUNT:-BD_VOLUME_RECENT_COUNT])
        == volume_peak
    )
    if not (initial_market_match or refresh_needed):
        data.note_bd_filter(False)
        return False, False
    data.note_bd_filter(True)

    latest, completed = await data.bd_oi_windows(symbol, dtn)
    if latest is None or len(completed) + 1 < OI_QUERY_LIMIT:
        return False, False

    oi_window = (*completed, latest.value)
    oi_baseline = oi_window[:-BD_OI_LOOKBACK_COUNT]
    oi_old = oi_window[-BD_OI_LOOKBACK_COUNT:-BD_OI_RECENT_COUNT]
    oi_old_peak = max(oi_old)
    if oi_window[-1] <= oi_old_peak:
        return False, False

    initial = initial_market_match and (
        indicators.sample_probability(oi_baseline, oi_old_peak)["chebyshev_upper_bound"]
        < SHORT_OI_CHEB_THRESHOLD
    )
    return initial, True


async def update_observation(data, symbol, bars, state, context):
    obs = state.observations.get(symbol)
    refresh_existing_bd = obs is not None and StrategyTag.BD in obs.strategy
    delete_existing_bd = refresh_existing_bd and bars.volumes[-1] >= max(
        bars.volumes[:-1]
    )

    if bars.closes[-2] < bars.price and bars.volumes[-1] >= max(
        bars.volumes[-VOLUME_LOOKBACK_PERIOD:]
    ):
        new = Observation(
            price=bars.price,
            timestamp=context.now.timestamp(),
            side=OrderSide.BUY,
            strategy=(StrategyTag.BZ,),
            name=symbol,
        )
        new = inherit_cooldown(new, None if delete_existing_bd else obs)
        return StatePatch(observations=((symbol, new),))

    if delete_existing_bd:
        return StatePatch(observations=((symbol, None),))

    initial_bd, refresh_bd = await evaluate_bd_observation(
        data,
        symbol,
        bars.closes,
        bars.volumes,
        context.now,
        refresh_needed=bool(refresh_existing_bd),
    )
    if initial_bd:
        new = Observation(
            price=bars.price,
            timestamp=context.now.timestamp(),
            side=OrderSide.SELL,
            strategy=(StrategyTag.BD,),
            name=symbol,
        )
        new = inherit_cooldown(new, obs)
        return StatePatch(observations=((symbol, new),))

    if refresh_existing_bd and refresh_bd:
        refreshed = obs.model_copy(
            update={
                "price": bars.price,
                "timestamp": context.now.timestamp(),
            }
        )
        return StatePatch(observations=((symbol, refreshed),))

    return StatePatch()
