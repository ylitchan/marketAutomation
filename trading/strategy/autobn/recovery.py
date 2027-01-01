"""核对账户快照，恢复有敞口但缺失本地仓位的标的。"""

import math
from uuid import uuid4

from trading.domain.decision import Decision, DecisionInputs
from trading.domain.market import AccountPositions
from trading.domain.numbers import positive_number
from trading.domain.order import ActionKind, TradeIntent
from trading.domain.position import OIStop, Position, PositionSide, StrategyTag
from trading.domain.state import StatePatch
from trading.markets.binance.records import verified_holding
from trading.strategy.autobn.management import resume_holding, with_account_entry
from trading.strategy.autobn.observation import after_flat
from trading.strategy.protection import rail_prices


def reconcile_positions(data, snapshot: AccountPositions | None, state, now):
    if snapshot is None:
        return StatePatch()
    actual = {(row["symbol"], row["positionSide"]): row for row in snapshot.rows}
    changes = []
    observations = []
    confirmed_flat = []
    verified_held = []
    sides = {symbol: side for symbol, side in state.recovery_ids}
    sides.update(state.pending_sides)
    sides.update(
        (symbol, check.position.position_side)
        for symbol, check in state.pending_holdings.items()
    )
    sides.update(
        (symbol, held.position_side) for symbol, held in state.positions.items()
    )
    restored = {}
    for symbol, side in sides.items():
        held = state.positions.get(symbol)
        waiting = state.pending_holdings.get(symbol)
        row = actual.get((symbol, side.value))
        if row is None:
            if snapshot.verified(symbol):
                confirmed_flat.append(symbol)
                if waiting is not None and waiting.action == "CLOSE":
                    obs = after_flat(
                        state.observations.get(symbol), waiting.position, now
                    )
                    observations.append((symbol, obs))
            continue
        entry = positive_number(row.get("entryPrice"))
        if (
            waiting is not None
            or symbol in state.pending_sides
            or (
                held is not None and held.pending_cost is not None and entry is not None
            )
        ):
            verified_held.append((symbol, verified_holding(row)))
        if held is None and waiting is not None:
            restored[symbol] = resume_holding(waiting.position, entry)
            changes.append((symbol, restored[symbol]))
        elif (
            held is not None
            and entry is not None
            and (held.pending_cost is not None or entry != held.entry_price)
        ):
            changes.append((symbol, with_account_entry(held, entry)))
    pending_recovery = {}
    for symbol, side in actual:
        held = restored.get(symbol) or state.positions.get(symbol)
        if held is None or held.position_side.value != side:
            pending_recovery[symbol] = side if symbol not in pending_recovery else None
    for symbol, side in pending_recovery.items():
        data.require_position_recovery(symbol, side)
        data.logger.warning(f"{symbol} 账户仓位缺少本地策略记录，进入N恢复流程")
    for symbol in data.recovery_symbols():
        if symbol not in pending_recovery and snapshot.verified(symbol):
            data.resolve_position_recovery(symbol)
    return StatePatch(
        positions=tuple(changes),
        observations=tuple(observations),
        confirmed_flat=tuple(confirmed_flat),
        verified_held=tuple(verified_held),
    )


async def recover_position(strategy, symbol, bars, state, context):
    patch = StatePatch()
    try:
        rows = await strategy.data.positions_for_recovery(symbol)
        waiting = state.pending_holdings.get(symbol)
        if waiting is not None:
            previous = waiting.position
            matching = next(
                (
                    row
                    for row in rows
                    if row["positionSide"] == previous.position_side.value
                ),
                None,
            )
            if matching is None:
                if not rows:
                    strategy.data.resolve_position_recovery(symbol)
                obs = state.observations.get(symbol)
                if waiting.action == "CLOSE":
                    obs = after_flat(obs, previous, context.now)
                return Decision(
                    StatePatch(observations=((symbol, obs),), confirmed_flat=(symbol,))
                )
            evidence = verified_holding(matching)
            held = strategy.resume_holding(previous, evidence.entry_price)
            if len(rows) == 1 and evidence.entry_price is not None:
                strategy.data.resolve_position_recovery(symbol)
            patch = StatePatch(
                positions=((symbol, held),), verified_held=((symbol, evidence),)
            )
            return Decision(patch)
        if not rows:
            strategy.data.resolve_position_recovery(symbol)
            if any(s == symbol for s, _ in state.recovery_ids):
                return Decision(StatePatch(confirmed_flat=(symbol,)))
            return Decision()
        if (
            len(rows) != 1
            or rows[0].get("symbol") != symbol
            or rows[0]["positionSide"] not in ("LONG", "SHORT")
        ):
            raise ValueError("当前单币单仓模型无法无歧义恢复该账户仓位")
        row = rows[0]
        side = PositionSide(row["positionSide"])
        entry = positive_number(row.get("entryPrice")) or 0.0
        atr = strategy.calculate_atr(bars)
        direction = 1 if side == PositionSide.LONG else -1
        target, stop = rail_prices(bars.midprice, direction, atr, -direction)
        if not all(math.isfinite(x) and x > 0 for x in (entry, atr, target, stop)):
            raise ValueError("恢复仓位的均价/ATR轨道无效")
        latest = threshold = None
        if side == PositionSide.LONG:
            latest = await strategy.stop_oi(symbol, require_current=False)
            threshold = await strategy.recovery_oi_threshold(
                symbol, context.now, latest
            )
        held = Position(
            take_profit=target,
            stop_loss=stop,
            stop_atr_sign=-direction,
            position_side=side,
            entry_price=entry,
            name=symbol,
            date=int(context.now.strftime("%Y%m%d")),
            strategy=(StrategyTag.N,),
            position_id=state.recovery_ids.get((symbol, side)) or uuid4().hex,
            guard=OIStop(open_interest=threshold) if threshold is not None else None,
        )
        patch = StatePatch(positions=((symbol, held),))
        strategy.data.resolve_position_recovery(symbol)
        strategy.data.logger.warning(
            f"{symbol} 实际仓位已重建为N；使用当前风控基准，未知历史DCA/止盈次数不回填"
        )
        if latest is not None and latest.value <= threshold:
            return Decision(
                patch,
                TradeIntent(
                    ActionKind.CLOSE,
                    symbol,
                    held.model_copy(update={"close_reason": "OI止损"}),
                    bars.price,
                    atr,
                ),
                inputs=DecisionInputs(
                    atr, oi_5m=latest, recovered_oi_threshold=threshold
                ),
            )
        return Decision(patch)
    except Exception as error:
        strategy.data.logger.error(
            f"{symbol} N持仓恢复失败，禁止新开仓并待下轮重试:{error}"
        )
        return Decision(patch)
