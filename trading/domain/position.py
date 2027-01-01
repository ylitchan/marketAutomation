from datetime import date as calendar_date
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

ASHARE_LOT_SIZE = 100


class PositionSide(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class StrategyTag(str, Enum):
    BZ = "BZ"
    BD = "BD"
    N = "N"
    BASIS = "Basis"
    DCA = "DCA"


class OIStop(BaseModel):
    model_config = ConfigDict(frozen=True)
    open_interest: float


class VolumeStop(BaseModel):
    model_config = ConfigDict(frozen=True)
    volume: float


class PendingCost(BaseModel):
    """等账户确认成本后再更新目标或首次止盈保护。后续止盈取代加仓目标。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    add_atr: float | None = Field(default=None, ge=0)
    first_profit_price: float | None = Field(default=None, gt=0)


class Position(BaseModel):
    model_config = ConfigDict(frozen=True)
    take_profit: float
    stop_loss: float
    position_side: PositionSide
    entry_price: float
    name: str
    date: int
    strategy: tuple[StrategyTag, ...]
    position_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    tp_count: int = 0
    pending_cost: PendingCost | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    stop_atr_sign: Literal[-1, 1] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    guard: OIStop | VolumeStop | None = None
    close_reason: str = ""
    long_short_ratio: str = ""
    basis_rate: str = ""

    @property
    def close_side(self):
        return (
            OrderSide.SELL if self.position_side == PositionSide.LONG else OrderSide.BUY
        )

    @property
    def open_side(self):
        return (
            OrderSide.BUY if self.position_side == PositionSide.LONG else OrderSide.SELL
        )

    @property
    def dca_count(self):
        return self.strategy.count(StrategyTag.DCA)

    def awaiting_cost(self):
        if self.pending_cost is not None:
            return self
        return self.model_copy(update={"pending_cost": PendingCost()})


class AshareInventory(BaseModel):
    """只锁最近买入日仍在仓内的股份。跨日按交易上下文解锁，不改快照。"""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    shares: int = Field(gt=0)
    last_buy_date: int = Field(ge=10000101, le=99991231)
    last_buy_shares: int = Field(gt=0)

    @model_validator(mode="after")
    def valid_lot(self):
        calendar_date.fromisoformat(str(self.last_buy_date))
        if self.last_buy_shares > self.shares or (
            self.last_buy_shares % ASHARE_LOT_SIZE
            and self.last_buy_shares != self.shares
        ):
            raise ValueError("最近买入量与持仓不符")
        return self

    def check_position(self, open_date: int, dca_count: int):
        opened = calendar_date.fromisoformat(str(open_date))
        if not dca_count:
            if (
                self.last_buy_date != open_date
                or self.shares != self.last_buy_shares
                or self.shares > ASHARE_LOT_SIZE
            ):
                raise ValueError("首仓日期或股数不符")
            return
        added = dca_count * ASHARE_LOT_SIZE
        if (
            self.last_buy_date <= open_date
            or self.shares > ASHARE_LOT_SIZE + added
            or self.last_buy_shares > added
        ):
            raise ValueError("库存与开仓日或累计买入量不符")
        last = calendar_date.fromisoformat(str(self.last_buy_date))
        first_weekday = 3 if opened.weekday() == 4 else 1
        if (last - opened).days <= first_weekday and self.last_buy_shares != min(
            added, self.shares
        ):
            raise ValueError("开仓后首个交易日的加仓不能提前解锁")

    @classmethod
    def initial(cls, day: int):
        return cls(
            shares=ASHARE_LOT_SIZE, last_buy_date=day, last_buy_shares=ASHARE_LOT_SIZE
        )

    def sellable(self, day: int) -> int:
        if day < self.last_buy_date:
            return 0
        return (
            self.shares - self.last_buy_shares
            if day == self.last_buy_date
            else self.shares
        )

    def add_lot(self, day: int) -> AshareInventory:
        if day < self.last_buy_date:
            raise ValueError("加仓日期早于最近买入日")
        bought = self.last_buy_shares if day == self.last_buy_date else 0
        return AshareInventory(
            shares=self.shares + ASHARE_LOT_SIZE,
            last_buy_date=day,
            last_buy_shares=bought + ASHARE_LOT_SIZE,
        )

    def average_after_add(self, entry: float, price: float) -> float:
        return (entry * self.shares + price * ASHARE_LOT_SIZE) / (
            self.shares + ASHARE_LOT_SIZE
        )

    def after_sale(self, quantity: float) -> AshareInventory | None:
        if not quantity.is_integer() or not 0 < quantity <= self.shares:
            raise ValueError("卖出股数无效")
        remaining = self.shares - int(quantity)
        if not remaining:
            return None
        return AshareInventory(
            shares=remaining,
            last_buy_date=self.last_buy_date,
            last_buy_shares=min(self.last_buy_shares, remaining),
        )


class AsharePosition(Position):
    model_config = ConfigDict(allow_inf_nan=False)
    inventory: AshareInventory
    entry_price: float = Field(strict=True, gt=0)
    close_reason: Literal["", "移动止损(轨道)"] = ""
    position_side: Literal[PositionSide.LONG] = PositionSide.LONG
    guard: VolumeStop | None = None
    pending_cost: None = Field(default=None, exclude=True)
    date: int = Field(strict=True, ge=10000101, le=99991231)

    @model_validator(mode="after")
    def valid_inventory(self):
        self.inventory.check_position(self.date, self.dca_count)
        return self


class PendingHolding(BaseModel):
    """成交后的策略快照不是敞口证明。仅在核实同向余仓后接管原仓保护。"""

    model_config = ConfigDict(frozen=True)
    action: Literal["ADD", "CLOSE"]
    position: Position


def format_strategy_tags(strategies):
    counts = {}
    for strategy in strategies:
        value = strategy.value if isinstance(strategy, Enum) else str(strategy)
        counts[value] = counts.get(value, 0) + 1
    return ",".join(f"{v}*{count}" if count > 1 else v for v, count in counts.items())
