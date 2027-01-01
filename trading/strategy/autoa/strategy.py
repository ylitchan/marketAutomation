"""A 股的交易日、观察池维护和模拟交易规则。"""

import asyncio
import datetime

import pandas as pd

from trading.domain.decision import Decision
from trading.domain.observation import Observation
from trading.domain.position import OrderSide, StrategyTag
from trading.domain.state import StatePatch
from trading.strategy.autoa.entry import stock_entry
from trading.strategy.autoa.management import manage_stock, stock_after_add
from trading.strategy.autoa.observation import (
    stock_observation_after_close,
    update_stock_observation,
)
from trading.strategy.base import MarketStrategy


class AUTOA(MarketStrategy):
    MARKET = "AUTOA"
    CYCLE_HOURS = "09-15"
    WEEKDAYS = "mon-fri"
    DAILY_HOUR = 15
    DAILY_MINUTE = 6
    OBSERVATION_TIMEOUT_SECONDS = 30 * 86400
    ATR_PERIOD = 5
    observation_after_close = staticmethod(stock_observation_after_close)
    position_after_add = staticmethod(stock_after_add)

    async def evaluate_signal(self, symbol, bars, state, context):
        return stock_entry(symbol, bars, state, context, self.calculate_atr)

    async def manage_position(self, symbol, bars, state, context):
        return manage_stock(symbol, bars, state, context, self.calculate_atr)

    async def prepare_cycle(self, now, state):
        return await self.data.context(now), StatePatch()

    def scan_candidates(self, state):
        return tuple(code for code in state.observations if code not in state.positions)

    async def daily_report_due(self, now):
        return await self.data.is_trading_day(now)

    async def prepare_instrument(self, symbol, state, context):
        if symbol in state.positions:
            return Decision()
        obs = state.observations.get(symbol)
        if obs is None or context.exit_only:
            return Decision(proceed=False)
        patch = StatePatch()
        if obs.reopen_pending_date is not None:
            if context.calendar_request is None:
                context.calendar_request = asyncio.create_task(
                    self.data.trading_calendar()
                )
            calendar = await context.calendar_request
            if calendar is None:
                return Decision(proceed=False)
            reopen = await self.data.reopen_timestamp(
                pd.Timestamp(obs.reopen_pending_date).to_pydatetime(), calendar=calendar
            )
            if reopen is None:
                return Decision(proceed=False)
            obs = obs.model_copy(
                update={"earliest_open_timestamp": reopen, "reopen_pending_date": None}
            )
            patch = StatePatch(observations=((symbol, obs),))
        now = context.now.timestamp()
        if obs.is_reopen_cooldown_active(now):
            return Decision(patch, proceed=False)
        if now - obs.timestamp > self.OBSERVATION_TIMEOUT_SECONDS:
            return Decision(StatePatch(observations=((symbol, None),)), proceed=False)
        if (
            datetime.datetime.fromtimestamp(now, datetime.UTC).date()
            == datetime.datetime.fromtimestamp(obs.timestamp, datetime.UTC).date()
        ):
            return Decision(patch, proceed=False)
        return Decision(patch)

    async def refresh_universe(self, now, state):
        pool, context = await self.data.limit_up_pool(now)
        if not pool:
            return False, StatePatch()
        semaphore = asyncio.Semaphore(8)

        async def build(code, name):
            async with semaphore:
                try:
                    bars = await self.data.fetch_bars(code, context)
                    if not bars:
                        return None
                    obs = state.observations.get(code)
                    if obs:
                        if StrategyTag.BZ in obs.strategy:
                            obs, _ = update_stock_observation(obs, bars)
                        obs = obs.model_copy(update={"timestamp": now.timestamp()})
                    else:
                        obs = Observation(
                            price=bars.price,
                            timestamp=now.timestamp(),
                            side=OrderSide.BUY,
                            strategy=(),
                            name=name,
                        )
                    return code, obs
                except Exception:
                    self.data.logger.exception(f"{code}收盘刷新失败")
                    return None

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(build(code, name)) for code, name in pool]
        changes = tuple(t.result() for t in tasks if t.result() is not None)
        self.data.invalidate_history()
        return True, StatePatch(observations=changes)

    def position_after_take_profit(self, intent, result):
        held = intent.position
        return held.model_copy(
            update={"inventory": held.inventory.after_sale(result.quantity)}
        )
