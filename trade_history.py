"""单市场的永久成交与持仓回放日志。单进程运行，按市场串行提交批次。"""

import asyncio
import datetime as dt
import hashlib
import json
import logging
import math
import os
import re
import stat
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


def strategy_version(filename):
    try:
        source = Path(filename).read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        logger.exception("无法获取策略版本")
        return None
    return hashlib.sha256(source).hexdigest()[:16]


def positive_number(raw):
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except TypeError, ValueError, OverflowError:
        return None
    return value if 0 < value < math.inf else None


def positive_integer(raw):
    return raw if type(raw) is int and raw > 0 else None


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
            _encode(event)
        return event
    except KeyError, ValueError, TypeError, OverflowError, RecursionError:
        logger.exception("成交归档字段无效，跳过该条日志")
        return None


def _repair_tail(stream, *, preserve_partial=False):
    end = stream.seek(0, os.SEEK_END)
    if not end:
        return
    stream.seek(end - 1)
    if stream.read(1) == b"\n":
        return
    offset = end
    while offset:
        start = max(0, offset - 4096)
        stream.seek(start)
        newline = stream.read(offset - start).rfind(b"\n")
        if newline >= 0:
            offset = start + newline + 1
            break
        offset = start
    stream.seek(offset)
    try:
        json.loads(stream.read())
    except ValueError, UnicodeError:
        logger.warning("忽略日志未完成的尾行: %s", stream.name)
        if not preserve_partial:
            stream.truncate(offset)
    else:
        stream.write(b"\n")


def _encode(row):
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


def _execution_ids(stream):
    ids = set()
    for number, line in enumerate(stream, 1):
        try:
            key = json.loads(line)["execution_id"]
            if not isinstance(key, str) or not key:
                raise ValueError("缺失成交编号")
        except ValueError, TypeError, KeyError:
            logger.error(
                "成交流水损坏，保留原行但无法据此去重: %s:%d", stream.name, number
            )
        else:
            ids.add(key)
    return ids


def trade_month_paths(directory):
    try:
        paths = list(directory.iterdir())
    except FileNotFoundError:
        return
    for path in paths:
        if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])\.jsonl", path.name):
            yield path


def trade_file_stat(path):
    # Python 3.14 的 is_file 会把读取文件属性失败当作文件不存在。
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"成交流水不是普通文件: {path}")
    return info


def trade_files(directory):
    for path in trade_month_paths(directory):
        trade_file_stat(path)
        yield path


def _seal_trade_tail(path):
    with path.open("rb") as stream:
        if not stream.seek(0, os.SEEK_END):
            return
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) == b"\n":
            return
    with path.open("r+b") as stream:
        _repair_tail(stream, preserve_partial=True)
        stream.flush()
        os.fsync(stream.fileno())
        return True


def _exclude_prior_fills(path, rows):
    month = path.stem
    start = month
    for row in rows:
        if not row.get("simulated"):
            signal = row.get("signal_time")
            start = min(start, signal[:7] if isinstance(signal, str) else "")
    if start == month:
        return rows
    for prior in trade_files(path.parent):
        if start <= prior.stem < month:
            _seal_trade_tail(prior)
            with prior.open("rb") as stream:
                ids = _execution_ids(stream)
            rows = [row for row in rows if row["execution_id"] not in ids]
            if not rows:
                break
    return rows


class TradeHistory:
    def __init__(self, market, state_file):
        self.root = Path(state_file).parent / "logs" / market.lower()
        self.unwritten = {}
        self._checks = []
        self._last = {}
        self._trade_index = None
        self.close_revision = 0
        self._tail_check = "startup"

    def enqueue_trade(self, event):
        if (event := validated_trade(event)) is None:
            return None
        return self.unwritten.setdefault(event["execution_id"], event)

    def forget_position(self, symbol):
        self._last.pop(symbol, None)

    def enqueue_check(self, row, slow):
        day_position = row["signal_time"][:10], row["position_id"]
        previous_key, previous = self._last.get(row["symbol"], (None, {}))
        if day_position != previous_key:
            previous = {}
        delta = {k: v for k, v in slow.items() if k not in previous or previous[k] != v}
        self._checks.append(row | delta)
        self._last[row["symbol"]] = day_position, slow

    def _append(self, kind, period, rows):
        path = self.root / kind / f"{period}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as stream:
            _repair_tail(stream)
            if kind == "trades":
                index = self._trade_index
                self._trade_index = None
                size = stream.seek(0, os.SEEK_END)
                if index is None or index[:2] != (path, size):
                    stream.seek(0)
                    ids = _execution_ids(stream)
                else:
                    ids = index[2]
                rows = [r for r in rows if r["execution_id"] not in ids]
                rows = _exclude_prior_fills(path, rows)
            stream.seek(0, os.SEEK_END)
            stream.write(b"".join(map(_encode, rows)))
            if kind == "trades":
                stream.flush()
                os.fsync(stream.fileno())
                ids.update(r["execution_id"] for r in rows)
                self._trade_index = path, stream.tell(), ids

    def _write_batch(self):
        published_close = False
        if self._tail_check:
            try:
                for path in trade_files(self.root / "trades"):
                    if _seal_trade_tail(path):
                        published_close = True
                # 重试期间其他月份或普通追加也可能已补齐尾行。
                published_close |= self._tail_check == "retry"
                self._tail_check = None
            except OSError:
                self._tail_check = "retry"
                logger.exception("成交流水尾行检查失败，下轮重试")
        trades, checks = defaultdict(list), defaultdict(list)
        for row in self.unwritten.values():
            trades[row["confirmed_time"][:7]].append(row)
        for row in self._checks:
            checks[row["signal_time"][:10]].append(row)
        for month, rows in trades.items():
            try:
                self._append("trades", month, rows)
            except Exception:
                logger.exception("成交日志写入失败，保留待重试")
            else:
                for row in rows:
                    del self.unwritten[row["execution_id"]]
                    if row.get("action") == "CLOSE":
                        published_close = True
        for day, rows in checks.items():
            try:
                self._append("market", day, rows)
            except Exception:
                self._last.clear()
                logger.exception("持仓行情日志写入失败，本批 %s 条可能缺失", len(rows))
        self._checks.clear()
        return published_close

    async def flush(self):
        if not self._tail_check and not self.unwritten and not self._checks:
            return
        # 调用方在写线程退出前不能重新使用批次缓冲区。
        task = asyncio.create_task(asyncio.to_thread(self._write_batch))
        cancelled = False
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            if task.result():
                self.close_revision += 1
        except Exception:
            logger.exception("回放日志批次写入失败，保留待写成交")
            self._last.clear()
            self._checks.clear()
        if cancelled:
            raise asyncio.CancelledError
