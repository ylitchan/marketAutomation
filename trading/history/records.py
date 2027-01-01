"""已确认成交的最小校验、JSON 行编码和持仓投影。"""

import datetime as dt
import json
import logging
import re

from trading.domain.numbers import positive_number
from trading.domain.position import (
    AsharePosition,
    OIStop,
    Position,
    VolumeStop,
    format_strategy_tags,
)

logger = logging.getLogger(__name__)


def history_text(value, *, required=False):
    if value is None and not required:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError("文本字段无效")
    # openpyxl 会静默截断超长文本。非法 XML 字符也不能原样写入工作簿。
    if len(value) > 32767 or re.search(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", value
    ):
        raise ValueError("文本无法写入 Excel")
    return value


def validated_trade(event):
    try:
        key = event["execution_id"]
        if not isinstance(key, str) or not key:
            raise ValueError("成交编号为空")
        confirmed = dt.datetime.fromisoformat(event["confirmed_time"])
        if event["confirmed_time"][:7] != confirmed.strftime("%Y-%m"):
            raise ValueError("确认时间格式无效")
        try:
            json.dumps(event, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except ValueError, TypeError, OverflowError:
            logger.error("成交含无效附加值，记为空值: %s", key)
            event = json.loads(
                json.dumps(event, default=lambda _: None), parse_constant=lambda _: None
            )
            encode_row(event)
        return event
    except KeyError, ValueError, TypeError, OverflowError, RecursionError:
        logger.exception("成交归档字段无效，跳过该条日志")
        return None


def encode_row(row):
    try:
        text = json.dumps(
            row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    except ValueError:
        normalized = json.loads(json.dumps(row), parse_constant=lambda _: None)
        text = json.dumps(
            normalized, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    return (text + "\n").encode("utf-8")


def record_position(position: Position, *, closed=False):
    guard = position.guard
    row = {
        "position_side": position.position_side.value,
        "strategy": format_strategy_tags(position.strategy),
        "open_date": position.date,
        "entry_price": position.entry_price,
        "take_profit": position.take_profit,
        "stop_loss": position.stop_loss,
        "stop_atr_sign": position.stop_atr_sign,
        "tp_count": position.tp_count,
        "dca_count": position.dca_count,
        "pending_cost": position.pending_cost.model_dump()
        if position.pending_cost
        else None,
        "oi_threshold": positive_number(guard.open_interest)
        if isinstance(guard, OIStop)
        else None,
        "volume_threshold": positive_number(guard.volume)
        if isinstance(guard, VolumeStop)
        else None,
    }
    if isinstance(position, AsharePosition):
        row["inventory"] = None if closed else position.inventory.model_dump()
    return row
