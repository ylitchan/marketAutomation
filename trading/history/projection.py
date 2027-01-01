"""同一轮决策的行情样本、订单信号及最终成交记录。"""

import math
from uuid import uuid4

from trading.clock import market_time
from trading.domain.market import OIReading
from trading.domain.numbers import positive_integer
from trading.domain.order import ActionKind, OrderSignal
from trading.history.records import record_position
from trading.version import STRATEGY_VERSION


def capture_signal(
    history,
    market,
    logger,
    symbol,
    bars,
    context,
    held,
    inputs,
    *,
    reversal,
    confirmation,
    intent,
):
    if inputs is None:
        return None
    signal = None
    try:
        tick = {
            "signal_time": market_time(context.now).isoformat(),
            "quote_ms": positive_integer(bars.quote_ms),
            "high": bars.highs[-1],
            "low": bars.lows[-1],
            "volume": bars.volumes[-1],
            "atr": inputs.atr if math.isfinite(inputs.atr) else None,
        }
        slow = {
            "strategy_version": STRATEGY_VERSION,
            "exit_only": inputs.exit_only,
            "reversal": reversal,
        }
        if market == "AUTOA":
            slow["previous_volume"] = bars.volumes[-2]
        else:
            slow["recovered_oi_threshold"] = inputs.recovered_oi_threshold
            for key, value in (
                ("oi_5m", inputs.oi_5m),
                ("oi_1h_peak", inputs.oi_1h_peak),
                ("reversal_oi_5m", confirmation.oi if confirmation else None),
                (
                    "reversal_oi_1h_peak",
                    confirmation.oi_1h_peak if confirmation else None,
                ),
            ):
                slow[key] = vars(value) if isinstance(value, OIReading) else value
        if intent is not None:
            signal = OrderSignal(**tick, **slow, hl2=bars.midprice)
        if held is not None:
            history.enqueue_check(
                {
                    **tick,
                    "symbol": symbol,
                    "position_id": held.position_id,
                    "price": bars.price,
                },
                {
                    **slow,
                    **record_position(held),
                    "intent": intent.kind.value if intent is not None else None,
                },
            )
    except Exception:
        logger.exception(f"{symbol}记录决策输入失败")
    return signal


def trade_event(market, order, result, position, confirmed_time):
    intent = order.intent
    simulated = market == "AUTOA"
    closing = intent.kind == ActionKind.CLOSE
    close_status = close_ratio = close_reason = None
    if closing:
        close_ratio = result.ratio if simulated else order.ratio
        close_reason = intent.exit_reason if simulated else intent.position.close_reason
        remaining = result.remaining_quantity
        close_status = (
            "unknown" if remaining is None else "full" if remaining == 0 else "partial"
        )
    return {
        "signal_time": None,
        "strategy_version": None,
        "quote_ms": None,
        "hl2": None,
        "atr": intent.atr,
        **(
            order.signal.model_dump(mode="json", exclude_unset=True)
            if order.signal
            else {}
        ),
        "market": market,
        "symbol": intent.symbol,
        "name": position.name,
        "position_id": position.position_id,
        "execution_id": order.client_order_id or uuid4().hex,
        "simulated": simulated,
        "action": intent.kind.value,
        "confirmed_time": confirmed_time,
        "exchange_order_id": result.exchange_order_id,
        "exchange_update_ms": result.exchange_update_ms,
        "signal_price": intent.price,
        "mark_price": None if simulated or closing else order.price,
        "order_quantity": order.quantity,
        "strategy_quantity": result.quantity,
        "quantity_step": order.quantity_step,
        "quantity": result.executed_quantity,
        "fill_price": result.fill_price,
        "average_price": result.average_price,
        "remaining_quantity": result.remaining_quantity,
        "close_status": close_status,
        "close_reason": close_reason,
        "requested_close_ratio": intent.ratio if closing else None,
        "order_close_ratio": close_ratio,
        "close_entry_price": result.entry_price if closing else None,
        "take_profit_stage": intent.take_profit_stage,
        "long_short_ratio": position.long_short_ratio or None,
        "basis_rate": position.basis_rate or None,
        "before": (
            None if intent.kind == ActionKind.OPEN else record_position(intent.position)
        ),
        **record_position(position, closed=close_status == "full"),
    }
