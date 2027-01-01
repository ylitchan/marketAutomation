import math

from trading.clock import market_time
from trading.domain.observation import Observation
from trading.domain.position import OrderSide, StrategyTag
from trading.strategy.indicators import sample_probability

VOLUME_CHEB_REQUIRED_HISTORY = 20
VOLUME_CHEB_SAMPLE_START_OFFSET = -20
VOLUME_CHEB_SAMPLE_END_OFFSET = -5
CHEBYSHEV_EXTREME_THRESHOLD = 0.01


def update_stock_observation(obs, bars):
    if not bars or bars.lows[-1] <= 0 or math.isnan(bars.lows[-1]):
        return obs, False
    if StrategyTag.BZ in obs.strategy:
        obs = obs.model_copy(update={"price": min(obs.price, bars.lows[-1])})
    volume = bars.volumes[-1]
    if len(bars) < VOLUME_CHEB_REQUIRED_HISTORY or not (
        bars.price > bars.opens[-1] > bars.highs[-2]
        and volume >= max(bars.volumes[VOLUME_CHEB_SAMPLE_END_OFFSET:])
    ):
        return obs, False
    sample = bars.volumes[VOLUME_CHEB_SAMPLE_START_OFFSET:VOLUME_CHEB_SAMPLE_END_OFFSET]
    stats = sample_probability(sample, volume, pandas_sample=True)
    triggered = (
        stats["deviation"] > 0
        and stats["chebyshev_upper_bound"] < CHEBYSHEV_EXTREME_THRESHOLD
    )
    if triggered:
        obs = obs.model_copy(
            update={
                "price": bars.lows[-1],
                "bz_reference_high": bars.highs[-2],
                "strategy": obs.strategy
                if StrategyTag.BZ in obs.strategy
                else (*obs.strategy, StrategyTag.BZ),
            }
        )
    return obs, triggered


def stock_observation_after_close(intent, state, now):
    obs = state.observations.get(intent.symbol) or Observation(
        price=intent.price,
        timestamp=now.timestamp(),
        side=OrderSide.BUY,
        strategy=(),
        name=intent.position.name,
    )
    return obs.model_copy(
        update={
            "strategy": tuple(tag for tag in obs.strategy if tag != StrategyTag.N),
            "earliest_open_timestamp": None,
            "reopen_pending_date": market_time(now).strftime("%Y-%m-%d"),
        }
    )
