import asyncio
from abc import ABC, abstractmethod

from trading.domain.decision import Decision
from trading.domain.market import MarketBars
from trading.domain.observation import Observation
from trading.domain.position import Position
from trading.domain.state import StatePatch, StateSnapshot
from trading.markets.base import MarketContext
from trading.strategy.indicators import wilder_atr


class MarketStrategy(ABC):
    MARKET: str
    CYCLE_HOURS = "*"
    WEEKDAYS = "*"
    DAILY_HOUR = 8
    DAILY_MINUTE = 0
    ATR_PERIOD: int

    def calculate_atr(self, bars: MarketBars) -> float:
        return wilder_atr(bars, self.ATR_PERIOD)

    def __init__(self, data):
        self.data = data

    @abstractmethod
    async def prepare_cycle(
        self,
        now,
        state: StateSnapshot,
        *,
        scan_group: asyncio.TaskGroup | None = None,
    ) -> tuple[MarketContext | None, StatePatch]: ...

    @abstractmethod
    def scan_candidates(self, state: StateSnapshot) -> tuple[str, ...] | None:
        """None 表示候选池尚未就绪，空元组表示本窗口没有候选。"""

    def recovery_candidates(self):
        return ()

    async def prepare_instrument(self, symbol, state, context):
        return Decision()

    @abstractmethod
    async def evaluate_signal(
        self, symbol, bars: MarketBars, state: StateSnapshot, context
    ) -> Decision: ...

    @abstractmethod
    async def manage_position(
        self, symbol, bars: MarketBars, state: StateSnapshot, context
    ) -> Decision: ...

    async def maintain_observation(self, symbol, bars, state, context) -> StatePatch:
        return StatePatch()

    async def reversal_signal(self, symbol, bars, state, context) -> Decision:
        return Decision()

    @abstractmethod
    async def refresh_universe(
        self, now, state: StateSnapshot
    ) -> tuple[bool, StatePatch]: ...

    async def daily_report_due(self, now):
        return True

    def observation_after_open(self, intent):
        return intent.observation

    @abstractmethod
    def observation_after_close(
        self, intent, state: StateSnapshot, now
    ) -> Observation | None: ...

    @abstractmethod
    def position_after_add(self, intent, result) -> Position: ...

    @abstractmethod
    def position_after_take_profit(self, intent, result) -> Position: ...
