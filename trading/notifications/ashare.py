"""AUTOA 的信号、成交和日报展示规则。"""

from trading.domain.order import ActionKind
from trading.domain.position import StrategyTag, format_strategy_tags
from trading.notifications.formatter import (
    DailyPosition,
    format_close_action,
    format_daily_positions_notification,
    format_trade_notification,
)

SIGNAL_CHANNEL = "wecom"
SIGNAL_BEFORE_ORDER = False


def signal_message(intent):
    held = intent.position
    return (
        f"==={held.name}**{format_strategy_tags(held.strategy)}**===\n价格:{intent.price:.2f}\n"
        f"止盈:{held.take_profit:.2f}\n止损:{held.stop_loss:.2f}\n收益率:{intent.signal_return:.2%}\n"
    )


def trade_message(order, result, position):
    if StrategyTag.N not in position.strategy:
        return None
    intent = order.intent
    close_reason = ""
    if intent.kind == ActionKind.OPEN:
        action = "开仓"
        details = {
            "价格": f"{intent.price:.2f}",
            "止盈": f"{intent.position.take_profit:.2f}",
            "止损": f"{intent.position.stop_loss:.2f}",
            "收益率": f"{intent.signal_return:.2%}",
        }
    elif intent.kind == ActionKind.ADD:
        action = "加仓"
        details = {
            "委托价格": f"{intent.price:.2f}",
            "止盈": f"{position.take_profit:.2f}",
            "止损": f"{position.stop_loss:.2f}",
        }
    else:
        remaining = result.remaining_quantity
        action = format_close_action(remaining)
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
    return format_trade_notification(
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
        common = {
            "quantity": shares,
            "name": f"{held.name}({code})",
            "strategy": format_strategy_tags(held.strategy),
            "direction": held.position_side.value,
            "entry_price": held.entry_price,
            "take_profit": held.take_profit,
            "stop_loss": held.stop_loss,
            "open_date": held.date,
            "currency": "CNY",
            "price_decimals": 2,
        }
        if bar is None:
            rows.append(
                DailyPosition(
                    **common, note="行情获取失败，暂不可估值（未计入总持仓金额）。"
                )
            )
            continue
        notional = bar["close"] * shares
        cost = held.entry_price * shares
        total += notional
        rows.append(
            DailyPosition(
                **common,
                current_price=bar["close"],
                notional=notional,
                unrealized_pnl=notional - cost,
                profit_rate=(notional - cost) / cost if cost > 0 else 0,
            )
        )
    return format_daily_positions_notification(
        "AUTOA", "总持仓金额", total, "CNY", rows
    )
