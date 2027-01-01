"""市场只读快照、核实的账户持仓与原子状态变更。"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from trading.domain.observation import Observation
from trading.domain.position import PendingHolding, Position, PositionSide


@dataclass(frozen=True)
class StateSnapshot:
    positions: Mapping[str, Position]
    observations: Mapping[str, Observation]
    recovery_ids: Mapping[tuple[str, PositionSide], str] = field(default_factory=dict)
    pending_sides: Mapping[str, PositionSide] = field(default_factory=dict)
    pending_holdings: Mapping[str, PendingHolding] = field(default_factory=dict)


class VerifiedHolding(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    entry_price: float | None = Field(strict=True, gt=0)
    quantity: float | None = Field(strict=True, gt=0)

    def size_changed(self, quantity):
        return (
            self.quantity is not None
            and quantity is not None
            and quantity > 0
            and self.quantity != quantity
        )


@dataclass(frozen=True)
class StatePatch:
    positions: tuple[tuple[str, Position | None], ...] = ()
    observations: tuple[tuple[str, Observation | None], ...] = ()
    confirmed_flat: tuple[str, ...] = ()
    verified_held: tuple[tuple[str, VerifiedHolding], ...] = ()
