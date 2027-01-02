"""AUTOBN 的信号、成交和日报展示规则。"""

from trading.domain.numbers import positive_number
from trading.domain.order import ActionKind
from trading.domain.position import PositionSide
from trading.notifications import formatter

SIGNAL_CHANNEL = "feishu"
SIGNAL_BEFORE_ORDER = True


def signal_message(intent):
    held = intent.position
    extra = {"基差率": held.basis_rate, "多空比": held.long_short_ratio or "N/A"}
    fields = formatter.signal_details(intent, extra=extra)
    return formatter.format_signal(intent.symbol, held, fields)


def trade_message(order, result, position):
    intent = order.intent
    is_long = position.position_side == PositionSide.LONG
    side = "多" if is_long else "空"
    close_reason = ""
    saved = order.confirmed_trade
    if saved:
        remaining = saved.get("remaining_quantity")
        quantity = positive_number(saved.get("strategy_quantity"))
        executed, fill_price = saved.get("quantity"), saved.get("fill_price")
    else:
        remaining, quantity = result.remaining_quantity, result.quantity
        executed, fill_price = result.executed_quantity, result.fill_price
    if intent.kind == ActionKind.CLOSE:
        action = f"{side}头{formatter.format_close_action(remaining)}"
        close_reason = intent.position.close_reason
        pnl = (intent.price - result.entry_price) * (1 if is_long else -1)
        details = {
            "策略触发价": intent.price,
            "委托平仓比例": f"{result.ratio:.2%}",
            "策略毛盈亏": f"{pnl * quantity} USDT" if quantity else "未知",
            "策略平仓收益": f"{pnl / result.entry_price:.2%}"
            if result.entry_price
            else "未知",
            "止盈次数": position.tp_count,
        }
    else:
        action = f"开{side}" if intent.kind == ActionKind.OPEN else f"{side}头加仓"
        rate = abs(intent.position.take_profit - order.price) / order.price
        details = {
            "杠杆": f"{order.leverage}x",
            "委托价格": order.price,
            "名义价值": f"{order.notional} USDT",
            "账户余额": f"{order.account_equity:.2f}",
            "仓位比例": f"{order.notional / order.account_equity:.2%}",
            "收益率": f"{rate:.2%}",
        }
    details["委托数量"] = order.quantity
    details["实际成交量"] = positive_number(executed) or "未知"
    details["成交均价"] = positive_number(fill_price) or "未知"
    return formatter.format_trade_notification(
        "AUTOBN",
        intent.symbol,
        position,
        action=action,
        details=details,
        close_reason=close_reason,
    )


async def build_daily_report(data, now, state):
    snapshot = await data.account_positions(now)
    if snapshot.unverified:
        raise ValueError("币安账户持仓未完整核实，暂不发布日报")
    equity = await data.account_equity()
    positions = []
    for row in snapshot.rows:
        symbol = row["symbol"]
        held = state.positions.get(symbol)
        notional = abs(float(row.get("notional") or 0))
        if (
            held is None
            or row.get("positionSide") != held.position_side.value
            or notional == 0
        ):
            continue
        pnl = float(row.get("unRealizedProfit") or 0)
        positions.append(
            formatter.DailyPosition(
                name=symbol,
                entry_price=positive_number(row.get("entryPrice")) or held.entry_price,
                currency="USDT",
                notional=notional,
                unrealized_pnl=pnl,
                profit_rate=pnl / notional,
                **formatter.holding_fields(held),
            )
        )
    return formatter.format_daily_positions_notification(
        "AUTOBN", "账户余额", equity, "USDT", positions
    )
