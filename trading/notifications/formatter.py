"""交易通知和每日持仓的通用展示格式。"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from trading.domain.order import TradeIntent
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


def holding_fields(held: Position):
    return {
        "strategy": format_strategy_tags(held.strategy),
        "direction": held.position_side.value,
        "take_profit": held.take_profit,
        "stop_loss": held.stop_loss,
        "open_date": held.date,
    }


def signal_details(
    intent: TradeIntent,
    price_spec: str = "",
    *,
    extra: Mapping[str, str | float] | None = None,
) -> dict[str, str | float]:
    held = intent.position
    return {
        "价格": format(intent.price, price_spec),
        **(extra or {}),
        "止盈": format(held.take_profit, price_spec),
        "止损": format(held.stop_loss, price_spec),
        "收益率": f"{intent.signal_return:.2%}",
    }


def format_signal(name: str, held: Position, details: Mapping[str, str | float]) -> str:
    header = f"==={name}**{format_strategy_tags(held.strategy)}**==="
    body = "\n".join(f"{label}:{value}" for label, value in details.items())
    return f"{header}\n{body}"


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
    fields = [
        ("策略", strategy),
        ("持仓方向", position.position_side.value),
        *details.items(),
    ]
    if reason := close_reason.strip():
        title += f"·{reason}"
        fields.append(("平仓依据", reason))
    body = "\n".join(f"- **{label}：** {value}" for label, value in fields)
    return TradeNotification(
        title, f"# ✅ {market} · {action}\n\n## {symbol}\n\n{body}"
    )


def format_close_action(remaining_quantity: float | None) -> str:
    if type(remaining_quantity) in (int, float) and 0 <= remaining_quantity < math.inf:
        return "全平" if remaining_quantity == 0 else "部分平仓"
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
    return "🟢" if value > 0 else "🔴" if value < 0 else "⚪"


_DIRECTIONS = {"LONG": "🟢 LONG", "SHORT": "🔴 SHORT"}


def _position_lines(row: DailyPosition) -> Iterator[str]:
    digits, currency = row.price_decimals, row.currency
    entry = _format_price(row.entry_price, digits)
    yield f"- **开仓价格：** `{entry} {currency}`"
    if row.quantity is not None:
        yield f"- **策略持仓股数：** `{row.quantity:,.0f}`"
    if row.current_price is not None:
        price = _format_price(row.current_price, digits)
        yield f"- **竞价行情价：** `{price} {currency}`"
    if row.notional is not None:
        yield f"- **名义价值：** `{_format_money(row.notional, currency)}`"
    if (pnl := row.unrealized_pnl) is not None:
        yield f"- **持仓盈亏：** {_change_icon(pnl)} **{_format_money(pnl, currency)}**"
    if (rate := row.profit_rate) is not None:
        yield f"- **持仓收益：** {_change_icon(rate)} **{rate:.2%}**"
    target = _format_price(row.take_profit, digits)
    stop = _format_price(row.stop_loss, digits)
    yield f"- **止盈 / 止损：** `{target}` / `{stop}`"
    yield f"- **开仓日期：** `{_format_open_date(row.open_date)}`"


def format_daily_positions_notification(
    market: str,
    summary_label: str,
    summary_value: float,
    currency: str,
    positions: Sequence[DailyPosition],
) -> TradeNotification:
    """将每日持仓排成适合 PushPlus Markdown 阅读的分节卡片。"""
    overview = [
        f"- **{summary_label}：** `{_format_money(summary_value, currency)}`",
        f"- **持仓数量：** `{len(positions)}`",
    ]
    sections = [f"# 📊 {market} · 每日持仓", "## 账户概览", "\n".join(overview)]
    if not positions:
        sections.append("> 当前暂无持仓。")
    for index, row in enumerate(positions, start=1):
        sections.append("---")
        direction = _DIRECTIONS.get(row.direction.upper(), row.direction or "方向未知")
        sections.append(f"## {index}. {row.name} · {direction}")
        sections.append(f"**策略：** `{row.strategy or 'N/A'}`")
        sections.append("\n".join(_position_lines(row)))
        if row.note:
            sections.append(f"> ⚠️ {row.note}")
    return TradeNotification(f"{market} 每日持仓", "\n\n".join(sections))
