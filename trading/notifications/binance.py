"""AUTOBN 的信号、成交和日报展示规则。"""

from trading.domain.numbers import positive_number
from trading.domain.order import ActionKind
from trading.domain.position import PositionSide, format_strategy_tags
from trading.notifications.formatter import (
    DailyPosition,
    format_close_action,
    format_daily_positions_notification,
    format_trade_notification,
)

SIGNAL_CHANNEL = "feishu"
SIGNAL_BEFORE_ORDER = True


def signal_message(intent):
    held = intent.position
    return (
        f"==={intent.symbol}**{format_strategy_tags(held.strategy)}**===\n价格:{intent.price}\n"
        f"基差率:{held.basis_rate}\n多空比:{held.long_short_ratio or 'N/A'}\n"
        f"止盈:{held.take_profit}\n止损:{held.stop_loss}\n收益率:{intent.signal_return:.2%}"
    )


def trade_message(order, result, position):
    intent = order.intent
    is_long = position.position_side == PositionSide.LONG
    side = "多" if is_long else "空"
    close_reason = ""
    if intent.kind == ActionKind.CLOSE:
        remaining = result.remaining_quantity
        if order.confirmed_trade is not None:
            remaining = order.confirmed_trade.get("remaining_quantity")
        action = f"{side}头{format_close_action(remaining)}"
        close_reason = intent.position.close_reason
        pnl = (intent.price - result.entry_price) * (1 if is_long else -1)
        details = {
            "委托价格": intent.price,
            "委托数量": result.original_quantity,
            "平仓比例": f"{result.ratio:.2%}",
            "平仓盈亏": f"{pnl * result.quantity} USDT",
            "平仓收益": f"{pnl / result.entry_price if result.entry_price else 0:.2%}",
            "止盈次数": position.tp_count,
        }
    else:
        action = f"开{side}" if intent.kind == ActionKind.OPEN else f"{side}头加仓"
        rate = abs(intent.position.take_profit - order.price) / order.price
        details = {
            "杠杆": f"{order.leverage}x",
            "委托数量": result.original_quantity,
            "委托价格": order.price,
            "名义价值": f"{order.notional} USDT",
            "账户余额": f"{order.account_equity:.2f}",
            "仓位比例": f"{order.notional / order.account_equity:.2%}",
            "收益率": f"{rate:.2%}",
        }
    return format_trade_notification(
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
    rows = snapshot.rows
    equity = await data.account_equity()
    positions = []
    for row in rows:
        held = state.positions.get(row["symbol"])
        notional = abs(float(row.get("notional", 0) or 0))
        if (
            held is None
            or row.get("positionSide") != held.position_side.value
            or notional == 0
        ):
            continue
        pnl = float(row.get("unRealizedProfit", 0) or 0)
        positions.append(
            DailyPosition(
                name=row["symbol"],
                strategy=format_strategy_tags(held.strategy),
                direction=row.get("positionSide") or "LONG",
                entry_price=positive_number(row.get("entryPrice")) or held.entry_price,
                notional=notional,
                unrealized_pnl=pnl,
                profit_rate=pnl / notional,
                take_profit=held.take_profit,
                stop_loss=held.stop_loss,
                open_date=held.date,
                currency="USDT",
            )
        )
    return format_daily_positions_notification(
        "AUTOBN", "账户余额", equity, "USDT", positions
    )
