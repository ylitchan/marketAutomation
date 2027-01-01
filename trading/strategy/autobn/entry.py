import math
from dataclasses import replace

from trading.domain.decision import Decision, DecisionInputs, EntryConfirmation
from trading.domain.order import ActionKind, TradeIntent
from trading.domain.position import (
    OIStop,
    OrderSide,
    Position,
    PositionSide,
    StrategyTag,
)
from trading.markets.binance.records import oi_reading
from trading.strategy import indicators
from trading.strategy.protection import signal_return

BASIS_RATE_THRESHOLD = 0.02
BD_OI_DRAWDOWN_RATIO = 0.1
CHEBYSHEV_EXTREME_THRESHOLD = 0.01
LONG_OI_CHEB_EXCLUDE_RECENT_COUNT = 6
MIN_CHEB_SAMPLE_SIZE = 2
OI_QUERY_LIMIT = 30
OI_DELTA_LONG_RATIO_WEIGHT = 0.4


def oi_stop_threshold(statistics):
    threshold = (
        statistics["mean"] + statistics["std"] / CHEBYSHEV_EXTREME_THRESHOLD**0.5
    )
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("计算出的OI止损阈值无效")
    return threshold


async def confirm_entry(data, symbol, position_side, dtn) -> EntryConfirmation:
    check = EntryConfirmation(None, oi="unavailable")
    try:
        if position_side == PositionSide.SHORT.value:
            latest, completed = await data.bd_oi_windows(symbol, dtn)
            if latest is None:
                return check
            passed = latest.value <= max(completed) * (1 - BD_OI_DRAWDOWN_RATIO)
            return EntryConfirmation(passed, oi=latest)

        if position_side != PositionSide.LONG.value:
            return EntryConfirmation(False)
        oi_5m = await data.oi_5m(symbol)
        if not oi_5m:
            return check
        current_oi = float(oi_5m[-1]["sumOpenInterest"])
        if not math.isfinite(current_oi) or current_oi <= 0:
            return replace(check, confirmed=False)
        check = EntryConfirmation(
            None,
            oi=oi_reading(current_oi, oi_5m[-1]),
            oi_1h_peak="unavailable",
        )
        oi_1h = await data.oi_history(symbol, dtn, "1h")
        if not oi_1h:
            return check
        end = len(oi_1h) - LONG_OI_CHEB_EXCLUDE_RECENT_COUNT
        if end < MIN_CHEB_SAMPLE_SIZE:
            return check
        values = [float(item["sumOpenInterest"]) for item in oi_1h]
        peak = max(values)
        if math.isfinite(peak):
            check = replace(check, oi_1h_peak=oi_reading(peak, oi_1h[-1]))
        if not current_oi >= peak:
            return replace(check, confirmed=False)
        sample = values[:end]
        chebyshev = indicators.sample_probability(sample, current_oi)
        if not chebyshev["chebyshev_upper_bound"] < CHEBYSHEV_EXTREME_THRESHOLD:
            return replace(check, confirmed=False)

        # 两个小时序列独立刷新，必须按样本末点时间戳配对。
        lsr_1h = await data.lsr_1h(symbol, dtn)
        if not lsr_1h:
            return check
        timestamp = int(oi_1h[end - 1]["timestamp"])
        reference = next(
            (row for row in reversed(lsr_1h) if int(row["timestamp"]) == timestamp),
            None,
        )
        if reference is None:
            return check

        def _extract_long_ratio(item):
            long_account = item.get("longAccount")
            if long_account is not None:
                return float(long_account)
            lsr = float(item["longShortRatio"])
            return lsr / (1 + lsr)

        blend = (
            sample[-1] * _extract_long_ratio(reference)
            + (current_oi - sample[-1]) * OI_DELTA_LONG_RATIO_WEIGHT
        ) / current_oi
        lsr_5m = await data.lsr_5m(symbol)
        if not lsr_5m:
            return check
        if blend < _extract_long_ratio(lsr_5m[0]):
            return replace(check, confirmed=False)
        return replace(
            check,
            confirmed=True,
            ratio=float(lsr_5m[0]["longShortRatio"]),
            threshold=oi_stop_threshold(chebyshev),
        )
    except Exception:
        data.logger.exception("检查增仓信号时发生错误")
        return check


def open_from_signal(
    symbol,
    bars,
    obs,
    now,
    side: PositionSide,
    confirmation: EntryConfirmation,
    atr,
    rails,
    basis,
) -> Decision:
    target, stop, sign = rails
    is_long = side == PositionSide.LONG
    ratio, threshold = confirmation.ratio, confirmation.threshold
    tags = obs.strategy
    if basis < -BASIS_RATE_THRESHOLD if is_long else basis > BASIS_RATE_THRESHOLD:
        tags = (*tags, StrategyTag.BASIS)
    obs = obs.model_copy(
        update={
            "strategy": tags,
            "side": OrderSide.BUY if is_long else OrderSide.SELL,
        }
    )
    held = Position(
        take_profit=target,
        stop_loss=stop,
        stop_atr_sign=sign,
        position_side=side,
        entry_price=bars.price,
        name=symbol,
        date=int(now.strftime("%Y%m%d")),
        strategy=tags,
        guard=OIStop(open_interest=threshold)
        if is_long and threshold is not None
        else OIStop(open_interest=0),
        long_short_ratio=f"{ratio:.4f}" if ratio is not None else "",
        basis_rate=f"{basis:.4%}",
    )
    return Decision(
        intent=TradeIntent(
            ActionKind.OPEN,
            symbol,
            held,
            bars.price,
            atr,
            observation=obs,
            signal_return=signal_return(bars.price, target),
        ),
        inputs=DecisionInputs(
            atr, oi_5m=confirmation.oi, oi_1h_peak=confirmation.oi_1h_peak
        ),
        confirmation=confirmation,
    )
