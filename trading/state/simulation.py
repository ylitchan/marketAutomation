"""重启时对模拟成交和下单前仓位做相同的校验。"""

import datetime as dt
import math
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from trading.clock import market_time
from trading.domain.numbers import positive_number
from trading.domain.observation import Observation
from trading.domain.position import (
    ASHARE_LOT_SIZE,
    AshareInventory,
    AsharePosition,
    StrategyTag,
    format_strategy_tags,
)
from trading.history.records import history_text, record_position, validated_trade


class SimulatedPosition(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    position_side: Literal["LONG"]
    strategy: str
    entry_price: float = Field(strict=True, gt=0)
    dca_count: int = Field(strict=True, ge=0)
    open_date: int = Field(strict=True, ge=10000101, le=99991231)
    inventory: AshareInventory | None
    stop_loss: float = Field(strict=True)
    stop_atr_sign: Literal[-1, 1] | None
    volume_threshold: float | None = Field(strict=True, gt=0)

    @property
    def is_n(self) -> bool:
        return "N" in self.strategy.split(",")

    @model_validator(mode="after")
    def valid_inventory(self):
        tags = "BZ,N" if self.is_n else "BZ"
        if self.dca_count:
            tags += ",DCA" if self.dca_count == 1 else f",DCA*{self.dca_count}"
        if self.strategy != tags:
            raise ValueError("模拟策略与加仓次数不符")
        if self.inventory is not None:
            self.inventory.check_position(self.open_date, self.dca_count)
        return self

    @property
    def _opening_terms(self):
        return self.open_date, self.is_n, self.volume_threshold

    def _accepts_prior_rail(self, prior) -> bool:
        # 普通 BZ 首次管理时可以补齐默认下轨。已选轨和 N 的固定止损不可改。
        return self.stop_atr_sign == prior or (
            not self.is_n and prior is None and self.stop_atr_sign == -1
        )

    def _accepts_prior_stop(self, prior: float) -> bool:
        return self.stop_loss == prior if self.is_n else self.stop_loss >= prior

    def check_successor(self, later: SimulatedPosition):
        previous, current = self.inventory, later.inventory
        added = ASHARE_LOT_SIZE * (later.dca_count - self.dca_count)
        if (
            previous is None
            or current is None
            or self._opening_terms != later._opening_terms
            or not later._accepts_prior_rail(self.stop_atr_sign)
            or not later._accepts_prior_stop(self.stop_loss)
            or added < 0
            or (added == 0 and later.entry_price != self.entry_price)
            or current.shares > previous.shares + added
            or current.last_buy_date < previous.last_buy_date
            or (
                current.last_buy_date > previous.last_buy_date
                and current.last_buy_shares > added
            )
            or (
                current.last_buy_date == previous.last_buy_date
                and current.last_buy_shares
                != min(current.shares, previous.last_buy_shares + added)
            )
        ):
            raise ValueError("同一模拟仓位的库存、成本或价格保护不连续")

    def matches(self, held: AsharePosition) -> bool:
        return (
            self.open_date == held.date
            and self.entry_price == held.entry_price
            and self.strategy == format_strategy_tags(held.strategy)
            and self.inventory == held.inventory
            and self.volume_threshold
            == (positive_number(held.guard.volume) if held.guard else None)
            and self._accepts_prior_rail(held.stop_atr_sign)
            and self._accepts_prior_stop(held.stop_loss)
        )


class SimulatedFill(SimulatedPosition):
    market: Literal["AUTOA"]
    simulated: Literal[True]
    execution_id: str = Field(min_length=1)
    name: str
    before: SimulatedPosition | None
    signal_time: AwareDatetime
    close_status: Literal["full", "partial"] | None
    close_reason: str | None
    long_short_ratio: str | None
    basis_rate: str | None
    order_quantity: float = Field(strict=True, gt=0)
    action: Literal["OPEN", "ADD", "CLOSE"]
    symbol: str
    position_id: str = Field(min_length=1)
    confirmed_time: AwareDatetime
    quantity: float = Field(strict=True, gt=0)
    strategy_quantity: float = Field(strict=True, gt=0)
    signal_price: float = Field(strict=True, gt=0)
    fill_price: float = Field(strict=True, gt=0)
    requested_close_ratio: float | None = Field(strict=True, gt=0, le=1)
    order_close_ratio: float | None = Field(strict=True, gt=0, le=1)
    close_entry_price: float | None = Field(strict=True, gt=0)
    remaining_quantity: float | None = Field(strict=True, ge=0)
    average_price: float | None = Field(strict=True, gt=0)

    def check_inventory(self):
        day = int(market_time(self.signal_time).strftime("%Y%m%d"))
        previous = self.before
        if previous is None:
            if (
                self.open_date != day
                or self.inventory != AshareInventory.initial(day)
                or self.entry_price != self.fill_price
            ):
                raise ValueError("模拟开仓与信号日或成本不符")
            return
        inventory = previous.inventory
        if (
            inventory is None
            or self._opening_terms != previous._opening_terms
            or self.stop_atr_sign != previous.stop_atr_sign
            or day <= self.open_date
            or self.stop_loss != previous.stop_loss
        ):
            raise ValueError("模拟成交与原库存、交易日或保护不符")
        if self.action == "ADD":
            if (
                self.inventory != inventory.add_lot(day)
                or self.entry_price
                != inventory.average_after_add(previous.entry_price, self.fill_price)
                or self.entry_price != self.average_price
            ):
                raise ValueError("模拟加仓与成交日、数量或成本不符")
        elif (
            self.requested_close_ratio != 1
            or self.order_quantity != inventory.sellable(day)
            or self.order_close_ratio != self.quantity / inventory.shares
            or self.quantity + self.remaining_quantity != inventory.shares
            or self.inventory != inventory.after_sale(self.quantity)
        ):
            raise ValueError("模拟平仓与可卖股数或余仓不符")

    @classmethod
    def from_trade(cls, trade):
        if not validated_trade(trade):
            raise ValueError("模拟成交缺少可恢复的流水")
        fill = cls.model_validate(trade)
        previous = fill.before
        for value in (fill.symbol, fill.name, fill.execution_id):
            history_text(value, required=True)
        history_text(f"{fill.name} {fill.symbol}")
        for value in (
            fill.strategy,
            fill.close_reason,
            fill.long_short_ratio,
            fill.basis_rate,
        ):
            history_text(value)
        closing = fill.action == "CLOSE"
        if (
            (previous is None) != (fill.action == "OPEN")
            or fill.dca_count
            != (previous.dca_count if previous else 0) + (fill.action == "ADD")
            or fill.quantity != fill.strategy_quantity
            or fill.quantity > fill.order_quantity
            or fill.fill_price != fill.signal_price
            or closing != (fill.requested_close_ratio is not None)
            or (fill.action == "ADD") != (fill.average_price is not None)
            or closing != (fill.order_close_ratio is not None)
            or closing != (fill.close_entry_price is not None)
            or closing != (fill.remaining_quantity is not None)
            or closing != (fill.close_status is not None)
        ):
            raise ValueError("模拟成交量价或平仓字段不一致")
        if closing:
            change = fill.signal_price - fill.entry_price
            status = "full" if fill.remaining_quantity == 0 else "partial"
            if (
                fill.close_status != status
                or not math.isfinite(change * fill.quantity)
                or not math.isfinite(change / fill.entry_price * 100)
                or fill.close_entry_price != previous.entry_price
                or fill.entry_price != previous.entry_price
                or fill.strategy != previous.strategy
            ):
                raise ValueError("模拟平仓与原仓成本、数量或策略不一致")
        elif fill.order_quantity != ASHARE_LOT_SIZE or fill.quantity != ASHARE_LOT_SIZE:
            raise ValueError("模拟开仓和加仓必须按整手成交")
        fill.check_inventory()
        return fill


def check_stock_fill(trade, seen):
    fill = SimulatedFill.from_trade(trade)
    if fill.execution_id in seen:
        raise ValueError("模拟成交编号重复，保留原始文件")
    return fill


def check_stock_observation(held: AsharePosition, obs: Observation | None):
    is_n = StrategyTag.N in held.strategy
    if is_n != bool(obs and StrategyTag.N in obs.strategy):
        raise ValueError("模拟持仓与观察的策略标记不符")
    if obs is None:
        return
    if obs.reopen_pending_date is not None:
        raise ValueError("在仓标的不能等待全平冷却")
    if obs.earliest_open_timestamp is not None:
        allowed = market_time(
            dt.datetime.fromtimestamp(obs.earliest_open_timestamp, dt.UTC)
        )
        if int(allowed.strftime("%Y%m%d")) > held.date:
            raise ValueError("在仓标的冷却时间晚于开仓日")


def check_stock_snapshot(positions, observations, rows):
    seen = set()
    latest = {}
    for row in rows:
        fill = check_stock_fill(row, seen)
        seen.add(fill.execution_id)
        previous = latest.get(fill.position_id)
        if previous is not None:
            if (
                fill.before is None
                or fill.symbol != previous.symbol
                or fill.name != previous.name
            ):
                raise ValueError("模拟成交与原仓号不符")
            previous.check_successor(fill.before)
        latest[fill.position_id] = fill
    for symbol, held in positions.items():
        check_stock_observation(held, observations.get(symbol))
        current = SimulatedPosition.model_validate(record_position(held))
        last = latest.get(held.position_id)
        if last is not None:
            if last.symbol != symbol or last.name != held.name:
                raise ValueError("模拟快照与成交标的不符")
            last.check_successor(current)
