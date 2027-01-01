"""共用的统计指标和 Wilder 平均真实波幅。"""

import pandas as pd

from trading.domain.market import MarketBars

ATR_HL2_CAP_RATIO = 0.1


def chebyshev_result(mean, std, value):
    deviation = value - mean
    if std == 0:
        k = float("inf") if deviation != 0 else 0.0
        upper = 0.0
    else:
        k = abs(deviation) / std
        upper = 1.0 if k <= 1 else 1 / k**2
    return {
        "mean": mean,
        "std": std,
        "k": k,
        "chebyshev_upper_bound": upper,
        "min_probability_in_range": 1 - upper,
        "deviation": deviation,
    }


def sample_probability(data, value, *, pandas_sample=False):
    if not len(data):
        raise ValueError("样本不能为空")
    if pandas_sample:
        series = pd.Series(data)
        mean = float(series.mean())
        std = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    else:
        mean = sum(data) / len(data)
        std = (
            (sum((x - mean) ** 2 for x in data) / (len(data) - 1)) ** 0.5
            if len(data) > 1
            else 0.0
        )
    return chebyshev_result(mean, std, value)


def wilder_atr(bars: MarketBars, period: int) -> float:
    """从当前日线窗口的首个完整周期起算，只对最终结果应用波幅上限。"""
    if len(bars) <= period:
        return 0.0
    # 两个行情源已校验最高价不低于最低价，真实波幅即覆盖前收的价格区间。
    ranges = []
    for high, low, previous in zip(
        bars.highs[1:], bars.lows[1:], bars.closes[:-1], strict=True
    ):
        if previous > high:
            high = previous
        elif previous < low:
            low = previous
        ranges.append(high - low)
    atr = sum(ranges[:period]) / period
    for value in ranges[period:]:
        atr = (atr * (period - 1) + value) / period
    cap = bars.midprice * ATR_HL2_CAP_RATIO
    return min(atr, cap) if cap > 0 else atr
