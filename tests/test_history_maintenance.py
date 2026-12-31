import asyncio
import datetime as dt
import json
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from zipfile import ZipFile

from openpyxl import load_workbook

import autoTrade_pm_refactored as t
from history_maintenance import HistoryMaintenance
from trade_history import TradeHistory

TODAY = dt.date(2026, 12, 31)


def event(key, market="AUTOBN", action="CLOSE"):
    return {
        "execution_id": key,
        "market": market,
        "action": action,
        "symbol": "TEST" if market == "AUTOBN" else "000001",
        "name": "测试",
        "confirmed_time": "2026-12-31T11:30:00+08:00",
        "signal_time": "2026-12-31T11:29:00+08:00",
        "position_side": "LONG",
        "close_entry_price": 100,
        "signal_price": 90,
        "strategy_quantity": 1,
        "order_close_ratio": 1,
    }


class MaintenanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bn = TradeHistory("AUTOBN", self.root / "a.json")
        self.stock = TradeHistory("AUTOA", self.root / "b.json")
        self.job = HistoryMaintenance((self.bn, self.stock))
        self.report = self.root / "logs" / "close_records.xlsx"

    def report_ids(self):
        with closing(load_workbook(self.report, read_only=True)) as workbook:
            return [[row[-1] for row in list(sheet.values)[1:]] for sheet in workbook]

    async def test_broken_stock_journal_does_not_stop_live_market_initialization(self):
        stock_path = self.root / "b.json"
        stock_path.write_text("{}")
        journal = self.root / "b.json.orders.jsonl"
        journal.write_bytes(b"broken\n")
        stock = t.create_engine("AUTOA", state_file=stock_path)
        live = Mock()
        live.strategy.MARKET = "AUTOBN"
        live.state.history = self.bn
        live.close = AsyncMock()
        jobs = []
        handlers = {}
        scheduler = Mock()
        scheduler.add_job.side_effect = lambda task, *args, **kw: jobs.append(task)
        scheduler.start.side_effect = lambda: handlers[t.signal.SIGTERM](
            t.signal.SIGTERM, None
        )
        engines = {"AUTOBN": live, "AUTOA": stock}
        with (
            patch.object(t, "create_engine", side_effect=engines.__getitem__),
            patch.object(t, "load_dotenv"),
            patch.object(t.logging, "basicConfig"),
            patch.object(t.atexit, "register") as register,
            patch.object(t.signal, "signal", side_effect=handlers.__setitem__),
            patch.object(t, "AsyncIOScheduler", return_value=scheduler),
            self.assertLogs(level="ERROR"),
        ):
            await asyncio.wait_for(t.main(), 5)
        live.initialize.assert_called_once()
        live.close.assert_awaited_once()
        self.assertEqual(jobs, [live.run_market_cycle, live.push_daily_report])
        self.assertNotIn(stock.state.save, [x.args[0] for x in register.call_args_list])
        self.assertEqual(journal.read_bytes(), b"broken\n")
        self.assertEqual(stock_path.read_text(), "{}")

    def fail_stat(self, source, method="stat"):
        original = getattr(Path, method)

        def fail(path, *args, **kwargs):
            if path == source:
                raise PermissionError("metadata unavailable")
            return original(path, *args, **kwargs)

        return patch.object(Path, method, fail)

    async def test_metadata_error_retries_sealing_before_report_refresh(self):
        directory = self.bn.root / "trades"
        directory.mkdir(parents=True)
        source = directory / "2026-12.jsonl"
        raw = json.dumps(event("previous")).encode()
        source.write_bytes(raw)
        with self.fail_stat(source), self.assertLogs(level="ERROR"):
            await self.bn.flush()
        self.assertEqual(source.read_bytes(), raw)
        await self.job.refresh(TODAY)
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(source.read_bytes(), raw + b"\n")
        self.assertEqual(self.report_ids(), [["previous"], []])

    async def test_unfinished_tail_cannot_replace_report_on_metadata_error(self):
        self.bn.enqueue_trade(event("first"))
        self.bn.enqueue_trade(event("second"))
        await self.bn.flush()
        await self.job.refresh(TODAY)
        previous = self.report.read_bytes()
        source = self.bn.root / "trades" / "2026-12.jsonl"
        complete = source.read_bytes()
        source.write_bytes(complete[:-1])
        self.stock.enqueue_trade(event("stock", "AUTOA"))
        await self.stock.flush()
        exists = Path.exists

        def inaccessible(path, **kw):
            return False if path == self.report else exists(path, **kw)

        with (
            patch.object(Path, "exists", inaccessible),
            self.fail_stat(self.report, "lstat"),
            self.assertLogs(level="ERROR") as errors,
        ):
            await self.job.refresh(TODAY)
        self.assertIsInstance(errors.records[0].exc_info[1], PermissionError)
        self.assertEqual(self.report.read_bytes(), previous)
        source.write_bytes(complete)
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["first", "second"], ["stock"]])

    async def test_cross_month_metadata_error_keeps_new_batch_until_deduplicated(self):
        original = event("original")
        self.bn.enqueue_trade(original)
        await self.bn.flush()
        directory = self.bn.root / "trades"
        source = directory / "2026-12.jsonl"
        next_month = "2027-01-01T10:00:00+08:00"
        self.bn.enqueue_trade(original | {"confirmed_time": next_month})
        self.bn.enqueue_trade(event("new") | {"confirmed_time": next_month})
        with self.fail_stat(source), self.assertLogs(level="ERROR"):
            await self.bn.flush()
        self.assertEqual(set(self.bn.unwritten), {"original", "new"})
        await self.bn.flush()
        self.assertFalse(self.bn.unwritten)
        ids = [
            json.loads(line)["execution_id"]
            for path in sorted(directory.glob("*.jsonl"))
            for line in path.read_bytes().splitlines()
        ]
        self.assertEqual(ids, ["original", "new"])

    async def test_startup_seals_complete_trade_tail_without_another_trade(self):
        directory = self.bn.root / "trades"
        directory.mkdir(parents=True)
        source = directory / "2026-12.jsonl"

        raw = json.dumps(event("before")).encode()
        source.write_bytes(raw)
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(source.read_bytes(), raw + b"\n")
        self.assertEqual(self.report_ids(), [["before"], []])

    async def test_successful_seal_after_transient_failure_refreshes_report(self):
        directory = self.bn.root / "trades"
        directory.mkdir(parents=True)
        source = directory / "2026-12.jsonl"
        source.write_bytes(json.dumps(event("first")).encode())
        with (
            patch("trade_history._seal_trade_tail", side_effect=PermissionError()),
            self.assertLogs(level="ERROR"),
        ):
            await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertFalse(self.report.exists())
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["first"], []])

    async def test_open_append_sealing_previous_close_refreshes_report_after_io_error(
        self,
    ):
        directory = self.bn.root / "trades"
        directory.mkdir(parents=True)
        source = directory / "2026-12.jsonl"
        source.write_bytes(json.dumps(event("previous")).encode())
        with (
            patch("trade_history._seal_trade_tail", side_effect=PermissionError()),
            self.assertLogs(level="ERROR"),
        ):
            await self.bn.flush()
            await self.job.refresh(TODAY)
            self.assertFalse(self.report.exists())
            self.bn.enqueue_trade(event("new", action="OPEN"))
            await self.bn.flush()
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["previous"], []])

    async def test_startup_preserves_truncated_tail_and_retry_does_not_duplicate(self):
        directory = self.bn.root / "trades"
        directory.mkdir(parents=True)
        source = directory / "2026-12.jsonl"

        first = json.dumps(event("before")).encode() + b"\n"
        prefix = b'{"execution_id":"later"'
        source.write_bytes(first + prefix)
        with self.assertLogs(level="WARNING"):
            await self.bn.flush()
        self.assertEqual(source.read_bytes(), first + prefix)
        self.bn.enqueue_trade(event("later"))
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["before", "later"], []])

    async def test_restart_regenerates_missing_report_from_both_markets(self):
        self.bn.enqueue_trade(event("bn"))
        self.stock.enqueue_trade(event("stock", "AUTOA"))
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        histories = tuple(
            TradeHistory(m, self.root / "s.json") for m in ("AUTOBN", "AUTOA")
        )
        await HistoryMaintenance(histories).refresh(TODAY)
        self.assertEqual(self.report_ids(), [["bn"], ["stock"]])
        self.assertFalse((self.root / "close_records.xlsx").exists())

    async def test_only_published_closes_trigger_another_report_and_errors_retry(self):
        await self.job.refresh(TODAY)
        with patch("history_maintenance.rebuild_close_report") as build:
            self.bn.enqueue_trade(event("open", action="OPEN"))
            await self.bn.flush()
            self.stock.enqueue_trade(event("stock", "AUTOA"))
            with (
                patch.object(self.stock, "_append", side_effect=OSError()),
                self.assertLogs(level="ERROR"),
            ):
                await self.stock.flush()
            await self.job.refresh(TODAY)
            build.assert_not_called()
        await self.stock.flush()
        with (
            patch(
                "history_maintenance.rebuild_close_report",
                side_effect=PermissionError(),
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.job.refresh(TODAY)
        self.assertFalse(self.report.exists())
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [[], ["stock"]])
        with patch("history_maintenance.rebuild_close_report") as build:
            await self.job.refresh(TODAY)
            build.assert_not_called()

    async def test_archive_is_daily_and_fault_isolated_by_market(self):
        for history in (self.bn, self.stock):
            directory = history.root / "market"
            directory.mkdir(parents=True)
            (directory / "2026-08-31.jsonl").write_bytes(b"sample\n")
        bad = self.bn.root / "market" / "2026-08.zip"
        bad.write_bytes(b"bad")
        self.bn.enqueue_trade(event("bn"))
        await self.bn.flush()
        with self.assertLogs(level="ERROR"):
            await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["bn"], []])
        with ZipFile(self.stock.root / "market" / "2026-08.zip") as archive:
            self.assertEqual(archive.read("2026-08-31.jsonl"), b"sample\n")
        self.assertEqual(bad.read_bytes(), b"bad")
        self.assertTrue((bad.parent / "2026-08-31.jsonl").exists())
        bad.unlink()
        with patch("history_maintenance.archive_market_history") as archive:
            await self.job.refresh(TODAY)
            archive.assert_not_called()
        await self.job.refresh(TODAY + dt.timedelta(days=1))
        self.assertFalse((bad.parent / "2026-08-31.jsonl").exists())
        self.assertTrue((self.bn.root / "trades" / "2026-12.jsonl").exists())

    async def test_slow_report_does_not_block_next_batch_or_lose_changes_at_shutdown(
        self,
    ):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        stop = asyncio.Event()
        from close_report import rebuild_close_report

        def slow_report(logs):
            count = rebuild_close_report(logs)
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise TimeoutError()
            return count

        self.bn.enqueue_trade(event("first"))
        await self.bn.flush()
        with patch(
            "history_maintenance.rebuild_close_report", side_effect=slow_report
        ) as build:
            task = asyncio.create_task(self.job.run(stop))
            try:
                await asyncio.wait_for(started.wait(), 2)
                self.stock.enqueue_trade(event("second", "AUTOA"))
                await asyncio.wait_for(self.stock.flush(), 2)
                self.assertEqual(self.report_ids(), [["first"], []])
                stop.set()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            finally:
                stop.set()
                release.set()
                await asyncio.wait_for(task, 4)
            self.assertEqual(build.call_count, 2)
        self.assertEqual(self.report_ids(), [["first"], ["second"]])
