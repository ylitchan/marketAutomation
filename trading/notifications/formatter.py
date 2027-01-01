"""交易通知和每日持仓的通用展示格式。"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from trading.domain.position import Position, format_strategy_tags


@dataclass(frozen=True)
class TradeNotification:
    title: str
    content: str


@dataclass(frozen=True)
class DailyPosition:
    """每日持仓通知中的单个持仓。"""

    name: str
    strategy: str
    direction: str
    entry_price: float
    take_profit: float
    stop_loss: float
    open_date: int | str
    currency: str
    notional: float | None = None
    unrealized_pnl: float | None = None
    profit_rate: float | None = None
    quantity: float | None = None
    current_price: float | None = None
    price_decimals: int = 8
    note: str | None = None


def format_trade_notification(
    market: str,
    symbol: str,
    position: Position,
    *,
    action: str,
    details: Mapping[str, str | float],
    close_reason: str,
) -> TradeNotification:
    strategy = format_strategy_tags(position.strategy) or "N/A"
    title = f"【{strategy}】{symbol} {action}"
    lines = [
        f"# ✅ {market} · {action}",
        "",
        f"## {symbol}",
        "",
        f"- **策略：** {strategy}",
        f"- **持仓方向：** {position.position_side.value}",
    ]
    lines.extend(f"- **{label}：** {value}" for label, value in details.items())
    if reason := close_reason.strip():
        title += f"·{reason}"
        lines.append(f"- **平仓依据：** {reason}")
    return TradeNotification(title=title, content="\n".join(lines))


def format_close_action(remaining_quantity: float | None) -> str:
    if type(remaining_quantity) in (int, float):
        if remaining_quantity == 0:
            return "全平"
        if 0 < remaining_quantity < math.inf:
            return "部分平仓"
    return "平仓（余仓待确认）"


def _format_money(value: float, currency: str) -> str:
    return f"{value:,.2f} {currency}"


def _format_price(value: float, decimals: int) -> str:
    formatted = f"{value:,.{decimals}f}"
    if decimals > 2:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted


def _format_open_date(value: int | str) -> str:
    date_text = str(value)
    if len(date_text) == 8 and date_text.isdigit():
        return f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:]}"
    return date_text


def _change_icon(value: float) -> str:
    if value > 0:
        return "🟢"
    if value < 0:
        return "🔴"
    return "⚪"


def _direction_label(direction: str) -> str:
    normalized = direction.upper()
    if normalized == "LONG":
        return "🟢 LONG"
    if normalized == "SHORT":
        return "🔴 SHORT"
    return direction or "方向未知"


def format_daily_positions_notification(
    market: str,
    summary_label: str,
    summary_value: float,
    currency: str,
    positions: Sequence[DailyPosition],
) -> TradeNotification:
    """将每日持仓排成适合 PushPlus Markdown 阅读的分节卡片。"""
    content_parts = [
        f"# 📊 {market} · 每日持仓",
        "",
        "## 账户概览",
        "",
        f"- **{summary_label}：** `{_format_money(summary_value, currency)}`",
        f"- **持仓数量：** `{len(positions)}`",
    ]

    if not positions:
        content_parts.extend(["", "> 当前暂无持仓。"])

    for index, position in enumerate(positions, start=1):
        content_parts.extend(
            [
                "",
                "---",
                "",
                f"## {index}. {position.name} · {_direction_label(position.direction)}",
                "",
                f"**策略：** `{position.strategy or 'N/A'}`",
                "",
                "- **开仓价格：** "
                f"`{_format_price(position.entry_price, position.price_decimals)} "
                f"{position.currency}`",
            ]
        )
        if position.quantity is not None:
            content_parts.append(f"- **策略持仓股数：** `{position.quantity:,.0f}`")
        if position.current_price is not None:
            content_parts.append(
                "- **竞价行情价：** "
                f"`{_format_price(position.current_price, position.price_decimals)} "
                f"{position.currency}`"
            )
        if position.notional is not None:
            content_parts.append(
                f"- **名义价值：** `{_format_money(position.notional, position.currency)}`"
            )
        if position.unrealized_pnl is not None:
            content_parts.append(
                f"- **持仓盈亏：** {_change_icon(position.unrealized_pnl)} "
                f"**{_format_money(position.unrealized_pnl, position.currency)}**"
            )
        if position.profit_rate is not None:
            content_parts.append(
                f"- **持仓收益：** {_change_icon(position.profit_rate)} "
                f"**{position.profit_rate:.2%}**"
            )
        content_parts.extend(
            [
                "- **止盈 / 止损：** "
                f"`{_format_price(position.take_profit, position.price_decimals)}` / "
                f"`{_format_price(position.stop_loss, position.price_decimals)}`",
                f"- **开仓日期：** `{_format_open_date(position.open_date)}`",
            ]
        )
        if position.note:
            content_parts.extend(["", f"> ⚠️ {position.note}"])

    return TradeNotification(
        title=f"{market} 每日持仓",
        content="\n".join(content_parts),
    )
