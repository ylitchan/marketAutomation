"""合并原订单、当前持仓和账户证据。先提交状态，再解除核仓和通知。"""

from dataclasses import replace

from trading.domain.order import ActionKind
from trading.domain.position import PendingCost, PendingHolding
from trading.domain.state import VerifiedHolding
from trading.history import projection


def settle_fill(
    strategy, store, logger, order, result, context, confirmed_time, *, durable
):
    intent = order.intent
    symbol, kind, position = intent.symbol, intent.kind, intent.position
    state = store.snapshot()
    active = state.positions.get(symbol)
    waiting = state.pending_holdings.get(symbol)
    observation = state.observations.get(symbol)
    verified = order.verified_holding
    replay = bool(order.confirmed_trade)
    different = active is not None and active.position_id != position.position_id
    detached = order.position_ended or different
    if detached and result.remaining_quantity != 0:
        result = replace(result, remaining_quantity=None, average_price=None)
    remaining, average = result.remaining_quantity, result.average_price
    clear_position = not different and (order.position_ended or remaining == 0)
    matched = durable and not detached
    resized = not detached and verified is not None and verified.size_changed(remaining)
    unverified = remaining is None and verified is None

    # 原订单用于统计，同仓补查沿用当前成本和保护，不重复应用已入账的成交。
    if active is not None and not detached and not replay:
        position = active.model_copy(update={"close_reason": position.close_reason})
    if kind == ActionKind.ADD:
        position = strategy.position_after_add(
            replace(intent, position=position), result
        )
    elif kind == ActionKind.CLOSE:
        if resized:
            position = strategy.resume_holding(position, average)
        elif position.pending_cost is not None:
            entry = average
            if entry is None and verified is None:
                entry = order.close_account_entry
            if entry is not None:
                position = strategy.with_account_entry(position, entry)
        if intent.take_profit_stage is not None or (
            intent.position.pending_cost is None
            and position.pending_cost is None
            and (result.ratio < 1 or remaining)
        ):
            position = strategy.position_after_take_profit(
                replace(intent, position=position), result
            )

    after = active
    if detached:
        if active is None and remaining != 0:
            strategy.data.require_position_recovery(symbol)
    elif kind == ActionKind.OPEN:
        if not (active and replay):
            if verified is not None:
                entry = verified.entry_price
                position = position.model_copy(
                    update={
                        "entry_price": entry or position.entry_price,
                        "pending_cost": PendingCost() if entry is None else None,
                    }
                )
            after = position
            observation = strategy.observation_after_open(intent)
    elif clear_position:
        after = None
    elif active is None and unverified:
        # 仅有原订单不是敞口证据，等待账户核仓后再恢复。
        strategy.data.require_position_recovery(symbol)
    elif replay and active is not None:
        if resized:
            after = strategy.resume_holding(active, average)
        elif average is not None and (kind == ActionKind.ADD or active.pending_cost):
            after = strategy.with_account_entry(active, average)
    elif active is None and durable:
        after = strategy.resume_holding(position, average)
    else:
        after = position

    if clear_position:
        if kind == ActionKind.CLOSE and (waiting or not (replay or verified)):
            observation = strategy.observation_after_close(intent, state, context.now)
        waiting = None
    elif matched and kind != ActionKind.OPEN:
        if not unverified:
            waiting = None
        elif not replay and (after is None or kind == ActionKind.CLOSE):
            waiting = PendingHolding(action=kind.value, position=position)
    try:
        trade = projection.trade_event(
            strategy.MARKET, order, result, position, confirmed_time
        )
    except Exception:
        logger.exception(f"{symbol}生成成交记录失败")
        trade = None
    store.commit_fill(
        symbol,
        after,
        observation,
        trade,
        durable=durable,
        clear_position=clear_position,
        pending_holding=waiting,
        verified_holding=VerifiedHolding(quantity=remaining, entry_price=average)
        if matched and remaining is not None and remaining > 0
        else None,
    )
    if matched and after is not None:
        strategy.data.resolve_position_recovery(
            symbol, matched_side=after.position_side.value
        )
    return position, result
