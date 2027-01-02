"""币安实盘策略；只在相应判断分支需要时读取下一项指标。"""

import math
from dataclasses import replace

from trading.domain.decision import Decision, DecisionInputs
from trading.domain.market import OIReading
from trading.domain.numbers import positive_number
from trading.domain.order import ActionKind, TradeIntent
from trading.domain.position import OIStop, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.markets.base import MarketContext
from trading.markets.binance.records import oi_reading
from trading.strategy import protection
from trading.strategy.autobn import entry, management, observation, recovery
from trading.strategy.base import MarketStrategy
from trading.strategy.indicators import sample_probability


def _protection_values(history):
    if not history or len(history) < entry.OI_QUERY_LIMIT:
        raise ValueError("OI保护所需小时数据不足")
    values = [float(row["sumOpenInterest"]) for row in history]
    if not all(0 < value < math.inf for value in values):
        raise ValueError("OI保护的小时数据无效")
    return values


class AUTOBN(MarketStrategy):
    MARKET = "AUTOBN"
    ATR_PERIOD = 7
    PARTIAL_CLOSE_RATIO = 0.7
    TAKE_PROFIT_DECAY_PER_MINUTE = 0.0001
    resume_holding = staticmethod(management.resume_holding)
    with_account_entry = staticmethod(management.with_account_entry)
    position_after_add = staticmethod(management.position_after_add)
    position_after_take_profit = staticmethod(management.position_after_take_profit)

    def positions_patch(self, snapshot, state, now):
        return recovery.reconcile_positions(self.data, snapshot, state, now)

    async def maintain_observation(self, symbol, bars, state, context):
        return await observation.update_observation(
            self.data, symbol, bars, state, context
        )

    async def check_side(self, symbol, position_side, now):
        return await entry.confirm_entry(self.data, symbol, position_side, now)

    async def prepare_cycle(self, now, state, *, scan_group=None):
        verify = (
            bool(state.pending_holdings)
            or any(held.pending_cost is not None for held in state.positions.values())
            or any(symbol in state.positions for symbol in self.data.recovery_symbols())
        )
        context = MarketContext(now)
        await self.data.bootstrap(
            now,
            verify_positions=verify,
            prefetch=(scan_group, context) if scan_group is not None else None,
        )
        patch = self.positions_patch(self.data.positions_snapshot(now), state, now)
        return context, patch

    def scan_candidates(self, state):
        return self.data.universe() or None

    def recovery_candidates(self):
        return self.data.recovery_symbols()

    async def prepare_instrument(self, symbol, state, context):
        if symbol not in state.positions and (
            symbol in state.pending_holdings or symbol in self.data.recovery_symbols()
        ):
            return Decision()
        obs = state.observations.get(symbol)
        if symbol not in state.positions and obs:
            if obs.is_reopen_cooldown_active(context.now.timestamp()):
                # 保留冷却载体，避免过期重建绕过禁开；行情和观察维护继续。
                return Decision()
            duration = (
                observation.BZ_OBSERVATION_TIMEOUT_SECONDS
                if StrategyTag.BZ in obs.strategy
                else observation.BD_OBSERVATION_TIMEOUT_SECONDS
            )
            if context.now.timestamp() - obs.timestamp > duration:
                return Decision(StatePatch(observations=((symbol, None),)))
        return Decision()

    async def refresh_universe(self, now, state):
        refreshed = await self.data.refresh(now)
        patch = self.positions_patch(self.data.positions_snapshot(now), state, now)
        return refreshed, patch

    async def evaluate_signal(self, symbol, bars, state, context):
        if symbol in self.data.recovery_symbols():
            return await recovery.recover_position(self, symbol, bars, state, context)
        if symbol in state.pending_holdings:
            return Decision()
        return await self._entry_signal(symbol, bars, state, context)

    def _exit_only(self, symbol, state):
        return (
            state.positions[symbol].pending_cost is not None
            or symbol in state.pending_holdings
            or symbol in self.data.recovery_symbols()
        )

    async def reversal_signal(self, symbol, bars, state, context):
        if self._exit_only(symbol, state):
            return Decision()
        obs = state.observations.get(symbol)
        held = state.positions[symbol]
        if obs is None or obs.side == held.open_side:
            return Decision()
        return await self._entry_signal(symbol, bars, state, context)

    async def _entry_signal(self, symbol, bars, state, context):
        obs = state.observations.get(symbol)
        if obs is None or obs.is_reopen_cooldown_active(context.now.timestamp()):
            return Decision()
        delta = bars.price - bars.closes[-2]
        if delta > 0:
            tag, side = StrategyTag.BZ, PositionSide.LONG
        else:
            tag, side = StrategyTag.BD, PositionSide.SHORT
        if delta == 0 or tag not in obs.strategy:
            return Decision()
        confirmation = await self.check_side(symbol, side.value, context.now)
        if not confirmation.confirmed:
            return Decision(confirmation=confirmation)
        atr = self.calculate_atr(bars)
        if not math.isfinite(atr) or atr <= 0:
            return Decision(confirmation=confirmation)
        return await entry.open_from_signal(
            self.data, symbol, bars, obs, context.now, side, confirmation, atr
        )

    async def manage_position(self, symbol, bars, state, context):
        held = state.positions[symbol]
        is_long = held.position_side == PositionSide.LONG
        price, atr = bars.price, self.calculate_atr(bars)
        inputs = DecisionInputs(atr, exit_only=self._exit_only(symbol, state))
        direction = 1 if is_long else -1
        # 旧仓缺少开仓行情，不能按当前价格重新判断是否突破。
        sign = held.stop_atr_sign or -direction
        mid = bars.midprice
        if math.isfinite(atr) and atr > 0:
            target, rail = protection.rail_prices(mid, direction, atr, sign)
        else:
            target, rail = mid, None
        stop = management.tightened_stop(held, price, rail, protect=held.tp_count > 0)
        repair_target = held.take_profit == 0 and rail is not None
        if stop != held.stop_loss or repair_target or held.stop_atr_sign is None:
            held = held.model_copy(
                update={
                    "take_profit": target if repair_target else held.take_profit,
                    "stop_loss": stop,
                    "stop_atr_sign": sign,
                }
            )
        price_stop = protection.price_stop_hit(held, price)
        has_oi_stop = protection.oi_stop_enabled(held)
        if not price_stop and has_oi_stop and held.tp_count > 0:
            try:
                history = await self.data.oi_history(
                    symbol, context.now, "1h", require_current=True
                )
                peak = max(_protection_values(history))
                inputs = replace(inputs, oi_1h_peak=oi_reading(peak, history[-1]))
                tightened = max(held.guard.open_interest, peak * 0.9)
                if tightened > held.guard.open_interest:
                    held = held.model_copy(
                        update={"guard": OIStop(open_interest=tightened)}
                    )
            except Exception as error:
                inputs = replace(inputs, oi_1h_peak="unavailable")
                self.data.logger.warning(
                    f"{symbol} 止盈后OI保护更新失败，保留原阈值继续退出检查:{error}"
                )
        reason = stage = None
        if price_stop:
            reason = "止盈后价格止损" if held.tp_count > 0 else "初始止损"
        elif stage := management.profit_stage(held, price, atr, direction):
            reason = "首次止盈" if stage == "first" else "止盈"
        elif has_oi_stop or (is_long and symbol not in self.data.recovery_symbols()):
            latest = recovered = None
            try:
                latest = await self.stop_oi(symbol, require_current=True)
                if not has_oi_stop:
                    recovered = await self.recovery_oi_threshold(
                        symbol, context.now, latest
                    )
            except Exception as error:
                inputs = replace(
                    inputs,
                    oi_5m=latest or "unavailable",
                    recovered_oi_threshold=None if has_oi_stop else "unavailable",
                )
                failure = "5m OI不可用" if has_oi_stop else "OI止损阈值恢复失败"
                self.data.logger.warning(
                    f"{symbol} {failure}，跳过本轮OI止损判断:{type(error).__name__}"
                )
            else:
                if not has_oi_stop:
                    held = held.model_copy(
                        update={"guard": OIStop(open_interest=recovered)}
                    )
                    self.data.logger.warning(
                        f"{symbol} 缺失OI止损阈值已按当前数据恢复:{recovered}，不是历史开仓阈值"
                    )
                inputs = replace(inputs, oi_5m=latest, recovered_oi_threshold=recovered)
                if latest.value <= held.guard.open_interest:
                    reason = "OI止损"

        intent = None
        if reason:
            ratio = self.PARTIAL_CLOSE_RATIO if stage else 1.0
            closing = held.model_copy(update={"close_reason": reason})
            intent = TradeIntent(
                ActionKind.CLOSE, symbol, closing, price, atr, ratio, stage
            )
        elif inputs.exit_only:
            self.data.logger.warning(f"{symbol} 账户仓位或均价待核实，仅保留退出检查")
        elif protection.crosses_add_threshold(
            held.position_side, price, held.entry_price, atr
        ):
            intent = TradeIntent(ActionKind.ADD, symbol, held, price, atr)
        else:
            gap = held.take_profit - held.entry_price
            decay = gap * self.TAKE_PROFIT_DECAY_PER_MINUTE * (1 + held.tp_count)
            held = protection.decay_target(held, atr, target, decay)
        changes = () if held is state.positions[symbol] else ((symbol, held),)
        return Decision(StatePatch(positions=changes), intent, inputs=inputs)

    def observation_after_open(self, intent):
        return intent.observation.model_copy(
            update={"strategy": intent.observation.strategy[:1]}
        )

    def observation_after_close(self, intent, state, now):
        return observation.after_flat(
            state.observations.get(intent.symbol), intent.position, now
        )

    async def stop_oi(self, symbol, *, require_current):
        rows = await self.data.oi_5m(symbol, require_current=require_current)
        if not rows:
            raise ValueError("缺少5m OI")
        latest = positive_number(rows[-1]["sumOpenInterest"])
        if latest is None:
            raise ValueError("5m OI必须为有限正数")
        return oi_reading(latest, rows[-1])

    async def recovery_oi_threshold(self, symbol, now, latest: OIReading):
        history = await self.data.oi_history(symbol, now, "1h")
        values = _protection_values(history)
        sample = values[: -entry.LONG_OI_CHEB_EXCLUDE_RECENT_COUNT]
        return entry.oi_stop_threshold(sample_probability(sample, latest.value))
