"""AUTOBN 的信号、成交和日报展示规则。"""

from trading.domain.numbers import positive_number
from trading.domain.order import ActionKind
from trading.domain.position import PositionSide, StrategyTag, format_strategy_tags
from trading.notifications.formatter import (
    DailyPosition,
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
    if intent.kind == ActionKind.CLOSE:
        pnl = (intent.price - result.entry_price) * (
            1 if position.position_side == PositionSide.LONG else -1
        )
        msg = (
            f"{intent.symbol} 平仓\n策略:{format_strategy_tags(position.strategy)}\n持仓方向:{position.position_side.value}"
            f"\n委托价格:{intent.price}\n委托数量:{result.original_quantity}\n平仓比例:{result.ratio:.2%}"
            f"\n平仓盈亏:{pnl * result.quantity} USDT\n平仓收益:{pnl / result.entry_price if result.entry_price else 0:.2%}"
            f"\n止盈次数:{position.tp_count}\n平仓依据:{intent.position.close_reason}"
        )
        return format_trade_notification("AUTOBN", "平仓", intent.symbol, msg)
    tags = (
        (*intent.position.strategy, StrategyTag.DCA)
        if intent.kind == ActionKind.ADD
        else intent.position.strategy
    )
    rate = abs(intent.position.take_profit - order.price) / order.price
    msg = (
        f"{intent.symbol} 开仓\n策略:{format_strategy_tags(tags)}\n持仓方向:{intent.position.position_side.value}"
        f"\n杠杆:{order.leverage}x\n委托数量:{result.original_quantity}\n委托价格:{order.price}\n名义价值:{order.notional} USDT"
        f"\n账户余额:{order.account_equity:.2f}\n仓位比例:{order.notional / order.account_equity:.2%}\n收益率:{rate:.2%}"
    )
    return format_trade_notification("AUTOBN", "开仓", intent.symbol, msg)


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
