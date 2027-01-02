"""AUTOA 的信号、成交和日报展示规则。"""

from trading.domain.order import ActionKind
from trading.domain.position import StrategyTag
from trading.notifications import formatter

SIGNAL_CHANNEL = "wecom"
SIGNAL_BEFORE_ORDER = False


def signal_message(intent):
    held = intent.position
    fields = formatter.signal_details(intent, ".2f")
    return formatter.format_signal(held.name, held, fields) + "\n"


def trade_message(order, result, position):
    if StrategyTag.N not in position.strategy:
        return None
    intent = order.intent
    close_reason = ""
    if intent.kind == ActionKind.OPEN:
        action = "开仓"
        details = formatter.signal_details(intent, ".2f")
    elif intent.kind == ActionKind.ADD:
        action = "加仓"
        details = {
            "委托价格": f"{intent.price:.2f}",
            "止盈": f"{position.take_profit:.2f}",
            "止损": f"{position.stop_loss:.2f}",
        }
    else:
        remaining = result.remaining_quantity
        action = formatter.format_close_action(remaining)
        close_reason = intent.exit_reason
        profit = intent.price / result.entry_price - 1 if result.entry_price > 0 else 0
        pnl = (intent.price - result.entry_price) * result.quantity
        details = {
            "委托价格": f"{intent.price:.2f}",
            "成交股数": result.quantity,
            "平仓比例": f"{result.ratio:.2%}",
            "剩余股数": remaining if remaining is not None else "待确认",
            "平仓盈亏": f"{pnl:.2f} CNY",
            "平仓收益": f"{profit:.2%}",
        }
    return formatter.format_trade_notification(
        "AUTOA",
        position.name,
        position,
        action=action,
        details=details,
        close_reason=close_reason,
    )


async def build_daily_report(data, now, state):
    rows = []
    total = 0
    for code, held in state.positions.items():
        bar = await data.daily_bar(code, now=now)
        shares = held.inventory.shares
        fields = formatter.holding_fields(held)
        if bar is None:
            fields["note"] = "行情获取失败，暂不可估值（未计入总持仓金额）。"
        else:
            price = bar["close"]
            notional = price * shares
            cost = held.entry_price * shares
            pnl = notional - cost
            total += notional
            fields.update(
                current_price=price,
                notional=notional,
                unrealized_pnl=pnl,
                profit_rate=pnl / cost if cost > 0 else 0,
            )
        rows.append(
            formatter.DailyPosition(
                name=f"{held.name}({code})",
                entry_price=held.entry_price,
                currency="CNY",
                quantity=shares,
                price_decimals=2,
                **fields,
            )
        )
    return formatter.format_daily_positions_notification(
        "AUTOA", "总持仓金额", total, "CNY", rows
    )
