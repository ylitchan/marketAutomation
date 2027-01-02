import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from trading.domain.market import OIReading
from trading.domain.observation import Observation
from trading.domain.position import AsharePosition, Position
from trading.domain.state import VerifiedHolding


class ActionKind(str, Enum):
    OPEN = "OPEN"
    ADD = "ADD"
    CLOSE = "CLOSE"


@dataclass(frozen=True)
class TradeIntent:
    kind: ActionKind
    symbol: str
    position: Position
    price: float
    atr: float = 0
    ratio: float = 1.0
    take_profit_stage: Literal["first", "regular"] | None = None
    observation: Observation | None = None
    signal_return: float = 0

    @property
    def order_side(self):
        if self.kind == ActionKind.CLOSE:
            return self.position.close_side
        return self.position.open_side


@dataclass(frozen=True)
class AshareIntent(TradeIntent):
    position: AsharePosition
    trading_day: int = field(kw_only=True)
    exit_reason: str = field(default="", kw_only=True)

    def is_current(self, active: Position | None, day: int) -> bool:
        if day != self.trading_day:
            return False
        if self.kind == ActionKind.OPEN:
            return active is None and self.position.date == day
        return active == self.position


class OrderSignal(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    signal_time: AwareDatetime
    strategy_version: str | None
    quote_ms: int | None = Field(default=None, strict=True, gt=0)
    high: float | None = None
    low: float | None = None
    volume: float | None = None
    previous_volume: float | None = None
    hl2: float | None = None
    atr: float | None = None
    oi_5m: OIReading | Literal["unavailable"] | None = None
    oi_1h_peak: OIReading | Literal["unavailable"] | None = None
    recovered_oi_threshold: float | Literal["unavailable"] | None = None
    exit_only: bool = False
    reversal: bool | Literal["unavailable"] = False
    reversal_oi_5m: OIReading | Literal["unavailable"] | None = None
    reversal_oi_1h_peak: OIReading | Literal["unavailable"] | None = None

    @field_validator("strategy_version", mode="before")
    @classmethod
    def valid_version(cls, value):
        return (
            value
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{16}", value)
            else None
        )


class ExecutionStatus(str, Enum):
    FILLED = "FILLED"
    FAILED = "FAILED"
    REVALIDATE = "REVALIDATE"
    NO_POSITION = "NO_POSITION"
    ABSENT = "ABSENT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ExecutionResult:
    status: ExecutionStatus
    quantity: float = 0
    price: float = 0
    entry_price: float = 0
    ratio: float = 1
    original_quantity: str | float = 0
    average_price: float | None = None
    remaining_quantity: float | None = None
    executed_quantity: float | None = None
    fill_price: float | None = None
    exchange_order_id: int | None = None
    exchange_update_ms: int | None = None
    fully_executed: bool = False

    @property
    def filled(self):
        return self.status == ExecutionStatus.FILLED


class FillReceipt(BaseModel):
    """已确认成交但尚未查完余仓，不是最终归档记录。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False, extra="forbid")
    client_order_id: str = Field(min_length=1)
    symbol: str
    position_id: str
    action: Literal["ADD", "CLOSE"]
    confirmed_time: AwareDatetime
    executed_quantity: float | None = Field(strict=True, gt=0)
    fill_price: float | None = Field(strict=True, gt=0)
    exchange_order_id: int | None = Field(strict=True, gt=0)
    exchange_update_ms: int | None = Field(strict=True, gt=0)

    def result(self, order):
        holding = order.verified_holding
        return ExecutionResult(
            ExecutionStatus.FILLED,
            self.executed_quantity or order.quantity,
            order.price,
            order.entry_price,
            order.ratio,
            order.quantity,
            average_price=holding.entry_price if holding else None,
            remaining_quantity=holding.quantity if holding else None,
            executed_quantity=self.executed_quantity,
            fill_price=self.fill_price,
            exchange_order_id=self.exchange_order_id,
            exchange_update_ms=self.exchange_update_ms,
        )


@dataclass(frozen=True)
class PreparedOrder:
    intent: TradeIntent
    quantity: float
    price: float
    entry_price: float
    ratio: float = 1
    leverage: int = 1
    account_equity: float = 0
    notional: float = 0
    no_position: bool = False
    client_order_id: str = ""
    signal: OrderSignal | None = None
    quantity_step: float | None = None
    receipt: FillReceipt | None = None
    confirmed_trade: dict | None = None
    position_ended: bool = False
    verified_holding: VerifiedHolding | None = None
    close_account_entry: float | None = None
