"""行情、持仓量读数和按标的核实的账户快照。"""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class MarketBars:
    """市场原始响应在数据源边界转换；策略只读取带单位含义的列。"""

    times: tuple = ()
    opens: tuple[float, ...] = ()
    highs: tuple[float, ...] = ()
    lows: tuple[float, ...] = ()
    closes: tuple[float, ...] = ()
    volumes: tuple[float, ...] = ()
    quote_ms: int | None = None

    def __post_init__(self):
        if (
            len(
                {
                    len(x)
                    for x in (
                        self.times,
                        self.opens,
                        self.highs,
                        self.lows,
                        self.closes,
                        self.volumes,
                    )
                }
            )
            != 1
        ):
            raise ValueError("K线列长度不一致")

    def __len__(self):
        return len(self.closes)

    @property
    def price(self):
        return self.closes[-1]

    @property
    def midprice(self):
        return (self.highs[-1] + self.lows[-1]) / 2


@dataclass(frozen=True)
class OIReading:
    value: float
    time_ms: int | None = None


@dataclass(frozen=True)
class AccountPositions:
    rows: tuple[Mapping, ...]
    unverified: frozenset[str | None] = frozenset()

    def verified(self, symbol):
        # 无法识别标的的坏行使缺席证据失效，不能据此删除未出现的本地仓。
        return None not in self.unverified and symbol not in self.unverified
