"""信号确认、实际使用的输入、策略变更与交易意图。"""

from dataclasses import dataclass, field
from typing import Literal

from trading.domain.market import OIReading
from trading.domain.order import TradeIntent
from trading.domain.state import StatePatch


@dataclass(frozen=True)
class EntryConfirmation:
    """confirmed 为 None 表示未能完成确认，已取到的读数仍供回放。"""

    confirmed: bool | None
    oi: OIReading | Literal["unavailable"] | None = None
    oi_1h_peak: OIReading | Literal["unavailable"] | None = None
    ratio: float | None = None
    threshold: float | None = None


@dataclass(frozen=True)
class DecisionInputs:
    """仅在实际决策时取值。None 表示没有查询，与查不到有效值不同。"""

    atr: float
    oi_5m: OIReading | Literal["unavailable"] | None = None
    oi_1h_peak: OIReading | Literal["unavailable"] | None = None
    recovered_oi_threshold: float | Literal["unavailable"] | None = None
    exit_only: bool = False


@dataclass(frozen=True)
class Decision:
    patch: StatePatch = field(default_factory=StatePatch)
    intent: TradeIntent | None = None
    proceed: bool = True
    inputs: DecisionInputs | None = None
    confirmation: EntryConfirmation | None = None
