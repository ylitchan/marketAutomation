"""扫描上下文、行情和订单执行的公共接口。"""

import asyncio
import datetime
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from trading.clock import market_time
from trading.domain.market import MarketBars
from trading.domain.order import (
    ExecutionResult,
    OrderSignal,
    PreparedOrder,
    TradeIntent,
)
from trading.domain.state import VerifiedHolding


@dataclass
class MarketContext:
    now: datetime.datetime
    start_date: str | None = None
    end_date: str | None = None
    exit_only: bool = False
    calendar_request: asyncio.Task | None = None
    universe_request: asyncio.Task[bool] | None = None

    @property
    def trading_day(self) -> int:
        return int(market_time(self.now).strftime("%Y%m%d"))


class InsufficientKlineHistory(ValueError):
    """已有历史真实不足，继续等待本轮推送不能补齐。"""


class MarketData(ABC):
    @abstractmethod
    async def fetch_bars(self, symbol: str, context: MarketContext) -> MarketBars: ...

    async def begin_slot(self, symbols, deadline):
        return tuple(symbols)

    async def extend_slot(self, symbols):
        """向本轮已有的行情批次加入刚恢复的普通候选。"""

    async def end_slot(self):
        return None

    async def wait_ready(self, symbol):
        return True

    def complete_slot_symbol(self, symbol):
        return None

    async def close(self):
        return None


class TradeExecutor(ABC):
    REQUIRES_ORDER_JOURNAL = False
    signal_revision = 0

    @abstractmethod
    async def prepare(
        self, intent: TradeIntent, *, on_holding=None
    ) -> PreparedOrder | None: ...

    @abstractmethod
    async def submit(self, order: PreparedOrder) -> ExecutionResult: ...

    async def prepare_retry(
        self, order: PreparedOrder, prior: VerifiedHolding | None
    ) -> PreparedOrder | None:
        return None

    def quote_still_valid(
        self, intent: TradeIntent, signal: OrderSignal | None
    ) -> bool:
        return False

    def signal_still_valid(
        self, intent: TradeIntent, signal: OrderSignal | None
    ) -> bool:
        return False

    async def submit_checked(
        self,
        order: PreparedOrder,
        prior: VerifiedHolding | None,
        *,
        revision: int,
        retry: bool,
        cancelled: Callable[[], int],
    ) -> ExecutionResult:
        raise NotImplementedError

    @abstractmethod
    async def reconcile(self, order: PreparedOrder) -> ExecutionResult: ...

    async def complete_result(
        self, order: PreparedOrder, result: ExecutionResult
    ) -> ExecutionResult:
        return result
