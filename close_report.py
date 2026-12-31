"""从两个市场已发布的成交流水重建策略平仓报表。"""

import json
import math
import os
import re
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.cell import Cell
from openpyxl.worksheet._writer import WorksheetWriter
from openpyxl.writer.excel import ExcelWriter
from openpyxl.xml.constants import MAX_ROW

from trade_history import history_text, trade_files

_SHANGHAI = ZoneInfo("Asia/Shanghai")
_SHEETS = {"AUTOBN": "币安期货", "AUTOA": "A股"}
_COLUMNS = (
    "平仓时间",
    "交易品种",
    "持仓方向",
    "开仓价格",
    "平仓价格",
    "平仓数量",
    "平仓盈亏(USDT/CNY)",
    "平仓收益率",
    "平仓比例",
    "策略标签",
    "平仓依据",
    "多空比",
    "基差率",
    "订单编号",
)


def _positive(event, field):
    value = event[field]
    if type(value) not in (int, float) or value <= 0 or not math.isfinite(value):
        raise ValueError(f"{field} 必须是有限正数")
    return value


def _close_row(event, market):
    if event["market"] != market:
        raise ValueError("市场与流水目录不符")
    timestamp = event["confirmed_time"]
    if not re.match(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", timestamp):
        raise ValueError("缺少平仓确认时间")
    confirmed = datetime.fromisoformat(timestamp)
    if confirmed.tzinfo is None:
        confirmed = confirmed.replace(tzinfo=_SHANGHAI)
    symbol = history_text(event["symbol"], required=True)
    if market == "AUTOA":
        symbol = f"{history_text(event['name'], required=True)} {symbol}"
    side = event["position_side"]
    if side not in ("LONG", "SHORT"):
        raise ValueError("持仓方向无效")
    entry = _positive(event, "close_entry_price")
    price = _positive(event, "signal_price")
    # 旧流水没有策略数量。这里还原原报表口径，不回填交易所成交量。
    quantity_field = "strategy_quantity"
    if quantity_field not in event:
        quantity_field = (
            "quantity" if event.get("quantity") is not None else "order_quantity"
        )
    quantity = _positive(event, quantity_field)
    ratio = _positive(event, "order_close_ratio")
    if ratio > 1:
        raise ValueError("平仓比例超过 100%")
    gain = price - entry if side == "LONG" else entry - price
    pnl = gain * quantity
    rate = gain / entry
    if not math.isfinite(pnl) or not math.isfinite(rate * 100):
        raise ValueError("平仓盈亏或收益率溢出")
    before = event.get("before")
    if before is not None and not isinstance(before, dict):
        raise ValueError("平仓前持仓无效")
    strategy = history_text((before or {}).get("strategy")) or history_text(
        event.get("strategy")
    )
    return (
        confirmed.astimezone(_SHANGHAI).strftime("%Y-%m-%d %H:%M:%S"),
        history_text(symbol),
        side,
        entry,
        price,
        quantity,
        pnl,
        f"{rate:.2%}",
        f"{ratio:.2%}",
        strategy,
        history_text(event.get("close_reason")),
        history_text(event.get("long_short_ratio")),
        history_text(event.get("basis_rate")),
        history_text(event["execution_id"], required=True),
    )


def _invalid_constant(value):
    raise ValueError(f"非法 JSON 常量 {value}")


def _market_rows(logs, market):
    directory = logs / market.lower() / "trades"
    rows = {}
    unfinished = None
    for path in sorted(trade_files(directory)):
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                # 换行是发布边界，追加中的尾行可能连 UTF-8 字符都还没写完。
                if not line.endswith(b"\n"):
                    unfinished = path
                    break
                try:
                    event = json.loads(
                        line.decode("utf-8"), parse_constant=_invalid_constant
                    )
                    if event["action"] in ("OPEN", "ADD"):
                        continue
                    if event["action"] != "CLOSE":
                        raise ValueError("未知成交动作")
                    row = _close_row(event, market)
                    rows.setdefault(event["execution_id"], row)
                    if len(rows) >= MAX_ROW:
                        raise ValueError("含表头的平仓记录超过 Excel 单表行数上限")
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    OverflowError,
                    RecursionError,
                ) as exc:
                    raise ValueError(f"成交流水无效 {path}:{number} {exc}") from exc
    return rows, unfinished


def _cell(sheet, value):
    if not isinstance(value, str):
        return value
    cell = Cell(sheet, value=value)
    cell.data_type = "s"  # 外部文本以等号开头时也不是公式。
    return cell


class _ReportWriter(ExcelWriter):
    def write_worksheet(self, ws):
        # 默认写法在 ZIP 写失败时会遗留 XML。纯数据表可直接写入 ZIP 成员。
        with (
            self._archive.open(ws.path[1:], "w") as stream,
            closing(WorksheetWriter(ws, out=stream)) as writer,
        ):
            writer.write()
        self.manifest.append(ws)


def rebuild_close_report(logs: Path) -> int:
    """返回去重后的平仓行数。没有平仓时不覆盖报表，读写异常交由调用方重试。"""
    sheets = {title: _market_rows(logs, market) for market, title in _SHEETS.items()}
    count = sum(len(rows) for rows, _ in sheets.values())
    if not count:
        return 0
    report = logs / "close_records.xlsx"
    for _, unfinished in sheets.values():
        if unfinished:
            # 只有确认不存在旧表时，才可用已封口的部分首次生成。
            try:
                report.lstat()
            except FileNotFoundError:
                break
            raise ValueError(f"成交流水尾行未发布 {unfinished}")
    with NamedTemporaryFile(dir=logs, delete_on_close=False) as tmp:
        book = Workbook()
        book.remove(book.active)
        for title, (rows, _) in sheets.items():
            sheet = book.create_sheet(title)
            sheet.append(_COLUMNS)
            for row in rows.values():
                sheet.append(_cell(sheet, value) for value in row)
        with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
            _ReportWriter(book, archive).write_data()
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()  # Windows 上替换前须释放句柄，退出上下文时清理未发布的文件。
        os.replace(tmp.name, report)
    return count
