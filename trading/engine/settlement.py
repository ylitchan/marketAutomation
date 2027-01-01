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
    symbol, kind = intent.symbol, intent.kind
    state = store.snapshot()
    active = state.positions.get(symbol)
    pending_holding = state.pending_holdings.get(symbol)
    observation = state.observations.get(symbol)
    different = active is not None and active.position_id != intent.position.position_id
    detached = order.position_ended or different
    remaining = result.remaining_quantity
    flat = remaining == 0 or order.position_ended
    if detached and remaining != 0:
        result = replace(result, remaining_quantity=None, average_price=None)
    position = intent.position
    resized = (
        not detached
        and order.verified_holding is not None
        and order.verified_holding.size_changed(remaining)
    )
    # 订单保留原始成本用于统计。当前仓位不能因补查退回发单时的旧成本。
    if active is not None and not detached and not order.confirmed_trade:
        position = active.model_copy(update={"close_reason": position.close_reason})
    if kind == ActionKind.CLOSE:
        if resized:
            position = strategy.resume_holding(position, result.average_price)
        elif position.pending_cost is not None:
            entry = result.average_price
            if entry is None and order.verified_holding is None:
                entry = order.close_account_entry
            if entry is not None:
                position = strategy.with_account_entry(position, entry)
    if kind == ActionKind.ADD:
        position = strategy.position_after_add(
            replace(intent, position=position), result
        )
    elif kind == ActionKind.CLOSE and (
        intent.take_profit_stage is not None
        or (
            intent.position.pending_cost is None
            and position.pending_cost is None
            and (result.ratio < 1 or result.remaining_quantity)
        )
    ):
        position = strategy.position_after_take_profit(
            replace(intent, position=position), result
        )

    after = active
    clear_position = not different and flat
    if detached:
        if active is None and remaining != 0:
            strategy.data.require_position_recovery(symbol)
    elif kind == ActionKind.OPEN:
        if not (active and order.confirmed_trade):
            if order.verified_holding is not None:
                entry = order.verified_holding.entry_price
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
    elif active is None and remaining is None and order.verified_holding is None:
        # 仅有原订单不等于持仓对象。通过账户恢复当前成本，保留尚未结束的仓号。
        strategy.data.require_position_recovery(symbol)
    elif order.confirmed_trade and active is not None:
        if resized:
            after = strategy.resume_holding(active, result.average_price)
        elif result.average_price is not None and (
            kind == ActionKind.ADD or active.pending_cost
        ):
            after = strategy.with_account_entry(active, result.average_price)
    elif active is None and durable:
        after = strategy.resume_holding(position, result.average_price)
    else:
        after = position

    if clear_position:
        if kind == ActionKind.CLOSE and (
            pending_holding is not None
            or (not order.confirmed_trade and not order.verified_holding)
        ):
            observation = strategy.observation_after_close(intent, state, context.now)
        pending_holding = None
    elif durable and not detached and kind != ActionKind.OPEN:
        if remaining is not None or order.verified_holding is not None:
            pending_holding = None
        elif not order.confirmed_trade and (after is None or kind == ActionKind.CLOSE):
            pending_holding = PendingHolding(action=kind.value, position=position)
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
        pending_holding=pending_holding,
        verified_holding=VerifiedHolding(
            quantity=remaining, entry_price=result.average_price
        )
        if durable and not detached and remaining is not None and remaining > 0
        else None,
    )
    if durable and after is not None and not detached:
        strategy.data.resolve_position_recovery(
            symbol, matched_side=after.position_side.value
        )
    return position, result
