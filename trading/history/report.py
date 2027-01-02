"""从两个市场已发布的成交流水重建策略平仓报表。"""

import json
import math
import os
import re
import zlib
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from openpyxl import Workbook, load_workbook
from openpyxl.cell import Cell
from openpyxl.worksheet._writer import WorksheetWriter
from openpyxl.writer.excel import ExcelWriter
from openpyxl.xml.constants import MAX_ROW

from trading.clock import market_time
from trading.history.records import history_text
from trading.history.writer import trade_file_stat, trade_month_paths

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


def _confirmed_time(timestamp: str) -> datetime:
    if not re.match(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", timestamp):
        raise ValueError("缺少平仓确认时间")
    return market_time(datetime.fromisoformat(timestamp))


def _close_row(event, market, confirmed: datetime):
    if event["market"] != market:
        raise ValueError("市场与流水目录不符")
    symbol = history_text(event["symbol"], required=True)
    if market == "AUTOA":
        name = history_text(event["name"], required=True)
        symbol = history_text(f"{name} {symbol}")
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
        confirmed.strftime("%Y-%m-%d %H:%M:%S"),
        symbol,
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


def _possible_shanghai_years(path: Path):
    year = int(path.stem[:4])
    if path.stem.endswith("-12"):
        return {year, year + 1}
    if path.stem.endswith("-01"):
        return {year, year - 1}
    return {year}


@dataclass
class _Month:
    rows: dict[str, tuple[int, tuple]] = field(default_factory=dict)
    unfinished: bool = False
    error: Exception | None = None
    blocked: set[int] = field(default_factory=set)


def _month_rows(path, market):
    month = _Month()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            # 换行是发布边界，追加中的尾行可能连 UTF-8 字符都还没写完。
            if not line.endswith(b"\n"):
                month.unfinished = True
                break
            confirmed = None
            try:
                # 先读出确认时间，再拒绝含 NaN 或 Infinity 的整行，避免误挡相邻年度。
                invalid = []
                event = json.loads(line.decode("utf-8"), parse_constant=invalid.append)
                if not isinstance(event, dict):
                    raise TypeError("成交记录不是对象")
                action = event.get("action")
                if action in ("OPEN", "ADD") and not invalid:
                    continue
                confirmed = _confirmed_time(event["confirmed_time"])
                if invalid:
                    raise ValueError(f"非法 JSON 常量 {invalid[0]}")
                if action != "CLOSE":
                    raise ValueError("未知成交动作")
                row = _close_row(event, market, confirmed)
                month.rows.setdefault(event["execution_id"], (confirmed.year, row))
            except (
                KeyError,
                TypeError,
                ValueError,
                OverflowError,
                RecursionError,
            ) as exc:
                if month.error is None:
                    month.error = ValueError(f"成交流水无效 {path}:{number} {exc}")
                if confirmed is None:
                    month.blocked.update(_possible_shanghai_years(path))
                else:
                    month.blocked.add(confirmed.year)
    return month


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


class _Year:
    def __init__(self):
        self.sheets: dict[str, dict[str, tuple]] = {
            title: {} for title in _SHEETS.values()
        }
        self.transfers: dict[int, list[tuple[str, str, tuple]]] = defaultdict(list)

    def retaining_transfers(self):
        sheets = {title: rows.copy() for title, rows in self.sheets.items()}
        for moves in self.transfers.values():
            for title, key, row in moves:
                sheets[title].setdefault(key, row)
        return sheets


def _visible_order_ids(report: Path):
    # 冷启动时流水中仍有历年重复编号，不能据此推断原表仍显示该行。
    column = len(_COLUMNS)
    try:
        with (
            report.open("rb") as stream,
            closing(load_workbook(stream, read_only=True, keep_links=False)) as book,
        ):
            visible = {}
            for title in _SHEETS.values():
                if title in book.sheetnames:
                    rows = book[title].iter_rows(
                        min_row=2, min_col=column, max_col=column, values_only=True
                    )
                    visible[title] = {key for (key,) in rows}
            return visible
    except (
        FileNotFoundError,
        BadZipFile,
        zlib.error,
        EOFError,
        KeyError,
        ValueError,
        SyntaxError,
    ):
        # 缺失或损坏的年度报表由流水重建。读写权限等 I/O 故障交给维护任务重试。
        return {}


def _write_report(report, sheets, unfinished):
    empty = not any(sheets.values())
    if unfinished or empty:
        try:
            report.lstat()
        except FileNotFoundError:
            if empty:
                return
        else:
            if unfinished:
                raise ValueError(f"成交流水尾行未发布 {unfinished}")
    with NamedTemporaryFile(dir=report.parent, delete_on_close=False) as tmp:
        book = Workbook()
        book.remove(book.active)
        for title, rows in sheets.items():
            if len(rows) >= MAX_ROW:
                raise ValueError("含表头的平仓记录超过 Excel 单表行数上限")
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


class CloseReports:
    """由一个后台任务串行调用。写入失败后再次调用只重试未发布的变更。"""

    def __init__(self, logs: Path):
        self.logs = logs
        self._months = {}
        self._published = {}

    def _read_month_snapshot(self, path: Path, market: str) -> _Month:
        cached_version, cached = self._months.get(path, (None, None))
        try:
            info = trade_file_stat(path)
            version = info.st_size, info.st_mtime_ns
            if version == cached_version:
                return cached
            month = _month_rows(path, market)
        except OSError as exc:
            if cached is None:
                raise
            return _Month(
                rows=cached.rows, error=exc, blocked=_possible_shanghai_years(path)
            )
        if month.error is None and not month.unfinished:
            self._months[path] = version, month
        elif cached is not None:
            month.rows = cached.rows | month.rows
        return month

    def _report_path(self, year):
        return self.logs / f"close_records_{year:04d}.xlsx"

    def _publish_years(self, years, blocked, unfinished, errors):
        def publish(year, sheets):
            if self._published.get(year) == sheets:
                return
            report = self._report_path(year)
            try:
                _write_report(report, sheets, unfinished.get(year))
            except Exception as exc:
                if isinstance(exc, MemoryError):
                    raise
                exc.add_note(f"平仓报表未更新 {report}")
                errors.append(exc)
                blocked.add(year)
            else:
                self._published[year] = sheets

        pending = {y: years[y] for y in sorted(years) if y not in blocked}
        while pending:
            ready = [
                year
                for year, annual in pending.items()
                if pending.keys().isdisjoint(annual.transfers)
            ]
            if not ready:
                # 年份互相接收记录时，先保留原行并写入新行，再清理重复项。
                ready = list(pending)
                for year in ready:
                    publish(year, pending[year].retaining_transfers())
            for year in ready:
                annual = pending.pop(year)
                if not blocked.isdisjoint(annual.transfers):
                    blocked.add(year)
                elif year not in blocked:
                    publish(year, annual.sheets)

    def rebuild(self) -> int:
        years = defaultdict(_Year)
        visible = self._published.copy()
        unfinished = {}
        blocked = set()
        errors = []
        count = 0
        for market, title in _SHEETS.items():
            owners = {}
            directory = self.logs / market.lower() / "trades"
            for path in sorted(trade_month_paths(directory)):
                month = self._read_month_snapshot(path, market)
                if month.error is not None:
                    blocked.update(month.blocked)
                    errors.append(month.error)
                if month.unfinished:
                    for year in _possible_shanghai_years(path):
                        unfinished[year] = path
                for key, (year, row) in month.rows.items():
                    annual = years[year]
                    owner = owners.setdefault(key, year)
                    if owner == year:
                        annual.sheets[title].setdefault(key, row)
                        continue
                    if year in blocked:
                        continue
                    if year not in visible:
                        try:
                            visible[year] = _visible_order_ids(self._report_path(year))
                        except OSError as exc:
                            errors.append(exc)
                            blocked.add(year)
                            continue
                    if key in visible[year].get(title, ()):
                        annual.transfers[owner].append((title, key, row))
            count += len(owners)

        self._publish_years(years, blocked, unfinished, errors)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("部分平仓报表未更新", errors)
        return count


def rebuild_close_report(logs: Path) -> int:
    """从永久流水全量重建各年报表，返回各市场独立去重后的平仓总行数。"""
    return CloseReports(logs).rebuild()
