"""AUTOA 的信号、成交和日报展示规则。"""

from trading.domain.order import ActionKind
from trading.domain.position import StrategyTag, format_strategy_tags
from trading.notifications.formatter import (
    DailyPosition,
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
    intent = order.intent
    if StrategyTag.N not in position.strategy:
        return None
    if intent.kind == ActionKind.OPEN:
        return format_trade_notification(
            "AUTOA", "开仓", position.name, signal_message(intent)
        )
    if intent.kind == ActionKind.ADD:
        msg = (
            f"{position.name} 加仓\n策略:{format_strategy_tags(position.strategy)}\n委托价格:{intent.price:.2f}\n"
            f"止盈:{position.take_profit:.2f}\n止损:{position.stop_loss:.2f}"
        )
        return format_trade_notification("AUTOA", "开仓", position.name, msg)
    profit = intent.price / result.entry_price - 1 if result.entry_price > 0 else 0
    pnl = (intent.price - result.entry_price) * result.quantity
    msg = (
        f"{position.name} 平仓\n策略:{format_strategy_tags(position.strategy)}\n持仓方向:{position.position_side.value}\n"
        f"委托价格:{intent.price:.2f}\n成交股数:{result.quantity}\n平仓比例:{result.ratio:.2%}\n"
        f"剩余股数:{result.remaining_quantity}\n平仓盈亏:{pnl:.2f} CNY\n"
        f"平仓收益:{profit:.2%}\n平仓依据:{intent.exit_reason}"
    )
    return format_trade_notification("AUTOA", "平仓", position.name, msg)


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
