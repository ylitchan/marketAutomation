import asyncio
import atexit
import datetime as dt
import json
import logging
import os
import signal
import struct
import tempfile
import threading
import unittest
import zlib
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from zipfile import ZipFile

from openpyxl import load_workbook

from trading import app
from trading.history.maintenance import HistoryMaintenance
from trading.history.report import CloseReports
from trading.history.writer import TradeHistory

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
        self.report = self.root / "logs" / "close_records_2026.xlsx"

    def report_ids(self, report=None):
        with closing(load_workbook(report or self.report, read_only=True)) as workbook:
            return [[row[-1] for row in list(sheet.values)[1:]] for sheet in workbook]

    async def test_broken_stock_journal_does_not_stop_live_market_initialization(self):
        stock_path = self.root / "b.json"
        stock_path.write_text("{}")
        journal = self.root / "b.json.orders.jsonl"
        journal.write_bytes(b"broken\n")
        stock = app.create_engine("AUTOA", state_file=stock_path)
        live = Mock()
        live.strategy.MARKET = "AUTOBN"
        live.executor.gateway.clock.sync = AsyncMock(return_value=False)
        live.state.history = self.bn
        live.close = AsyncMock()
        jobs = []
        handlers = {}
        scheduler = Mock()
        scheduler.add_job.side_effect = lambda task, *args, **kw: jobs.append(task)
        scheduler.start.side_effect = lambda: handlers[signal.SIGTERM](
            signal.SIGTERM, None
        )
        engines = {"AUTOBN": live, "AUTOA": stock}
        with (
            patch.object(app, "create_engine", side_effect=engines.__getitem__),
            patch.object(app, "load_dotenv"),
            patch.object(logging, "basicConfig"),
            patch.object(atexit, "register") as register,
            patch.object(signal, "signal", side_effect=handlers.__setitem__),
            patch("trading.scheduler.AsyncIOScheduler", return_value=scheduler),
            self.assertLogs(level="ERROR"),
        ):
            await asyncio.wait_for(app.main(), 5)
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
            patch(
                "trading.history.writer._seal_trade_tail", side_effect=PermissionError()
            ),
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
            patch(
                "trading.history.writer._seal_trade_tail", side_effect=PermissionError()
            ),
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

    async def test_late_and_utc_closes_update_only_their_shanghai_year(self):
        prior = self.report.with_name("close_records_2024.xlsx")
        following = self.report.with_name("close_records_2027.xlsx")
        self.bn.enqueue_trade(event("prior") | {"confirmed_time": "2024-06-01T12:00"})
        self.bn.enqueue_trade(event("current"))
        self.bn.enqueue_trade(event("next") | {"confirmed_time": "2027-01-02T10:00:00"})
        await self.bn.flush()
        tomorrow = TODAY + dt.timedelta(days=1)
        await self.job.refresh(tomorrow)
        self.assertEqual(self.report_ids(prior), [["prior"], []])
        self.assertEqual(self.report_ids(), [["current"], []])
        self.assertEqual(self.report_ids(following), [["next"], []])

        opened = []
        original = Path.open

        def track(path, *args, **kwargs):
            if path.suffix == ".jsonl":
                opened.append(path)
            return original(path, *args, **kwargs)

        for record, changed in (
            (event("utc") | {"confirmed_time": "2026-12-31T16:00:00Z"}, following),
            (event("late"), self.report),
        ):
            self.bn.enqueue_trade(record)
            await self.bn.flush()
            with (
                patch.object(Path, "open", track),
                patch("os.replace", wraps=os.replace) as replace,
            ):
                await self.job.refresh(tomorrow)
            self.assertEqual(
                [Path(c.args[1]) for c in replace.call_args_list], [changed]
            )
        self.assertNotIn(self.bn.root / "trades/2024-06.jsonl", opened)
        self.assertEqual(self.report_ids(), [["current", "late"], []])
        self.assertEqual(self.report_ids(following), [["utc", "next"], []])

    async def test_move_duplicate_preserves_other_rows_in_each_year(self):
        following = self.report.with_name("close_records_2027.xlsx")
        self.bn.enqueue_trade(event("current"))
        self.bn.enqueue_trade(event("utc") | {"confirmed_time": "2026-12-31T16:00:00Z"})
        self.bn.enqueue_trade(event("next") | {"confirmed_time": "2027-01-02T10:00:00"})
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(following), [["utc", "next"], []])
        self.bn.enqueue_trade(event("next"))
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["current", "next"], []])
        self.assertEqual(self.report_ids(following), [["utc"], []])

    async def test_failed_destination_keeps_existing_close_until_its_year_is_written(
        self,
    ):
        following = self.report.with_name("close_records_2027.xlsx")
        other = self.report.with_name("close_records_2028.xlsx")
        self.bn.enqueue_trade(
            event("same") | {"confirmed_time": "2027-01-02T10:00:00+08:00"}
        )
        await self.bn.flush()
        await self.job.refresh(TODAY)
        previous = following.read_bytes()
        self.bn.enqueue_trade(
            event("same") | {"confirmed_time": "2026-07-01T10:00:00+08:00"}
        )
        self.stock.enqueue_trade(
            event("other", "AUTOA") | {"confirmed_time": "2028-01-03T10:00:00+08:00"}
        )
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        replace = os.replace

        def busy(src, dst):
            if Path(dst) == self.report:
                raise PermissionError("busy")
            replace(src, dst)

        with patch("os.replace", busy), self.assertLogs(level="ERROR"):
            await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(other), [[], ["other"]])
        self.assertEqual(following.read_bytes(), previous)
        self.assertFalse(self.report.exists())
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["same"], []])
        self.assertEqual(self.report_ids(following), [[], []])

    async def test_offset_crossing_writes_later_destination_before_removing_old_close(
        self,
    ):
        target = self.report.with_name("close_records_2027.xlsx")
        self.bn.enqueue_trade(
            event("same") | {"confirmed_time": "2027-01-01T00:30:00+09:00"}
        )
        self.stock.enqueue_trade(
            event("stock", "AUTOA") | {"confirmed_time": "2027-02-01T10:00:00+08:00"}
        )
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        await self.job.refresh(TODAY)
        previous = self.report.read_bytes()
        self.assertEqual(self.report_ids(), [["same"], []])
        self.bn.enqueue_trade(
            event("same") | {"confirmed_time": "2026-12-31T16:15:00Z"}
        )
        await self.bn.flush()
        replace = os.replace

        def busy(src, dst):
            if Path(dst) == target:
                raise PermissionError("busy")
            replace(src, dst)

        with patch("os.replace", busy), self.assertLogs(level="ERROR"):
            await self.job.refresh(TODAY)
        self.assertEqual(self.report.read_bytes(), previous)
        self.assertEqual(self.report_ids(target), [[], ["stock"]])
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(target), [["same"], ["stock"]])
        self.assertEqual(self.report_ids(), [[], []])

    async def prepare_opposite_transfers(self):
        following = self.report.with_name("close_records_2027.xlsx")
        other = self.report.with_name("close_records_2028.xlsx")
        bn = event("shared")
        stock = event("shared", "AUTOA")
        self.bn.enqueue_trade(bn | {"confirmed_time": "2027-01-01T00:30:00+09:00"})
        self.stock.enqueue_trade(
            stock | {"confirmed_time": "2027-01-02T10:00:00+08:00"}
        )
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["shared"], []])
        self.assertEqual(self.report_ids(following), [[], ["shared"]])
        previous = following.read_bytes()

        self.bn.enqueue_trade(bn | {"confirmed_time": "2026-12-31T16:15:00Z"})
        self.stock.enqueue_trade(stock)
        self.stock.enqueue_trade(
            event("other", "AUTOA") | {"confirmed_time": "2028-02-03T10:00:00+08:00"}
        )
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        return following, other, previous

    async def test_busy_year_preserves_opposite_transfers_across_markets(self):
        following, other, previous = await self.prepare_opposite_transfers()
        replace = os.replace

        def busy(src, dst):
            if Path(dst) == following:
                raise PermissionError("busy")
            replace(src, dst)

        lock = following.open("rb") if os.name == "nt" else patch("os.replace", busy)
        with lock, self.assertLogs(level="ERROR") as errors:
            await self.job.refresh(TODAY)
        self.assertIsInstance(errors.records[0].exc_info[1], PermissionError)
        self.assertEqual(following.read_bytes(), previous)
        self.assertEqual(self.report_ids()[0], ["shared"])
        self.assertEqual(self.report_ids(other), [[], ["other"]])

        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [[], ["shared"]])
        self.assertEqual(self.report_ids(following), [["shared"], []])
        with closing(load_workbook(following, read_only=True)) as book:
            self.assertEqual(book["币安期货"]["A2"].value, "2027-01-01 00:15:00")

    async def test_completed_transfer_does_not_block_new_year_after_restart(self):
        following = self.report.with_name("close_records_2027.xlsx")
        new_year = {"confirmed_time": "2027-01-02T10:00:00+08:00"}
        self.bn.enqueue_trade(event("moved") | new_year)
        self.bn.enqueue_trade(event("current") | new_year)
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.bn.enqueue_trade(event("moved"))
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["moved"], []])
        self.assertEqual(self.report_ids(following), [["current"], []])
        previous = self.report.read_bytes()
        job = HistoryMaintenance((self.bn, self.stock))
        replace = os.replace

        def busy(src, dst):
            if dst == self.report:
                raise PermissionError("busy")
            replace(src, dst)

        with patch("os.replace", busy):
            for key in ("first", "second"):
                self.stock.enqueue_trade(event(key, "AUTOA") | new_year)
                await self.stock.flush()
                with self.assertLogs(level="ERROR"):
                    await job.refresh(TODAY)
            self.assertEqual(self.report.read_bytes(), previous)
            self.assertEqual(
                self.report_ids(following), [["current"], ["first", "second"]]
            )
        with patch("os.replace", wraps=replace) as retry:
            await job.refresh(TODAY)
        self.assertEqual([call.args[1] for call in retry.call_args_list], [self.report])

    async def test_corrupt_compressed_sheet_is_rebuilt_from_ledger(self):
        following, _, _ = await self.prepare_opposite_transfers()
        with ZipFile(self.report) as archive:
            sheet = archive.getinfo("xl/worksheets/sheet1.xml")
        data = bytearray(self.report.read_bytes())
        name_size, extra_size = struct.unpack_from(
            "<HH", data, sheet.header_offset + 26
        )
        # 保持 ZIP 目录完整，仅将第一个 DEFLATE 块设为保留类型。
        data[sheet.header_offset + 30 + name_size + extra_size] |= 0b110
        self.report.write_bytes(data)
        with ZipFile(self.report) as archive, self.assertRaises(zlib.error):
            archive.read(sheet.filename)
        job = HistoryMaintenance((self.bn, self.stock))
        with self.assertNoLogs(level="ERROR"):
            await job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [[], ["shared"]])
        self.assertEqual(self.report_ids(following), [["shared"], []])

    async def test_restart_with_busy_year_cannot_reintroduce_removed_duplicates(self):
        following, _, _ = await self.prepare_opposite_transfers()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [[], ["shared"]])
        self.assertEqual(self.report_ids(following), [["shared"], []])
        previous = following.read_bytes()
        replace = os.replace

        def busy(src, dst):
            if Path(dst) == following:
                raise PermissionError("busy")
            replace(src, dst)

        job = HistoryMaintenance((self.bn, self.stock))
        with patch("os.replace", busy), self.assertLogs(level="ERROR"):
            await job.refresh(TODAY)
        self.assertEqual(following.read_bytes(), previous)
        self.assertEqual(self.report_ids(), [[], ["shared"]])
        await job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [[], ["shared"]])
        self.assertEqual(self.report_ids(following), [["shared"], []])

    async def test_corrupt_annual_workbook_does_not_block_rebuilding_opposite_transfers(
        self,
    ):
        following, _, _ = await self.prepare_opposite_transfers()
        await self.job.refresh(TODAY)
        for defect in ("broken archive", "missing sheet"):
            with self.subTest(defect=defect):
                if defect == "broken archive":
                    self.report.write_bytes(b"not a workbook")
                else:
                    with closing(load_workbook(following)) as book:
                        del book["币安期货"]
                        book.save(self.report)
                job = HistoryMaintenance((self.bn, self.stock))
                with self.assertNoLogs(level="ERROR"):
                    await job.refresh(TODAY)
                self.assertEqual(self.report_ids(), [[], ["shared"]])
                self.assertEqual(self.report_ids(following), [["shared"], []])

    async def test_opposite_transfers_do_not_invent_a_duplicate_only_year(self):
        following, _, _ = await self.prepare_opposite_transfers()
        self.stock.enqueue_trade(
            event("shared", "AUTOA")
            | {"simulated": True, "confirmed_time": "2029-02-01T10:00:00+08:00"}
        )
        await self.stock.flush()
        ledger = self.stock.root / "trades/2029-02.jsonl"
        self.assertEqual(json.loads(ledger.read_bytes())["execution_id"], "shared")
        empty = self.report.with_name("close_records_2029.xlsx")
        for job in (self.job, HistoryMaintenance((self.bn, self.stock))):
            await job.refresh(TODAY)
            self.assertEqual(self.report_ids(), [[], ["shared"]])
            self.assertEqual(self.report_ids(following), [["shared"], []])
            self.assertFalse(empty.exists())

    async def test_identifiable_bad_boundary_month_only_blocks_its_shanghai_year(self):
        following = self.report.with_name("close_records_2027.xlsx")
        old = event("old") | {"confirmed_time": "2026-12-08T11:00:00+08:00"}
        self.bn.enqueue_trade(old)
        self.stock.enqueue_trade(
            event("stock", "AUTOA") | {"confirmed_time": "2027-02-01T10:00:00+08:00"}
        )
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        await self.job.refresh(TODAY)
        previous = self.report.read_bytes()
        source = self.bn.root / "trades/2026-12.jsonl"
        raw = source.read_bytes() + json.dumps(event("late")).encode() + b"\n"
        broken = old | {"execution_id": "broken", "strategy_quantity": None}
        source.write_bytes(raw + json.dumps(broken).encode() + b"\n")
        self.stock.enqueue_trade(
            event("fresh", "AUTOA") | {"confirmed_time": "2027-02-02T10:00:00+08:00"}
        )
        await self.stock.flush()
        with patch("os.replace", wraps=os.replace) as replace:
            for _ in range(2):
                with self.assertLogs(level="ERROR"):
                    await self.job.refresh(TODAY)
                self.assertEqual(self.report.read_bytes(), previous)
                self.assertEqual(self.report_ids(following), [[], ["stock", "fresh"]])
            repaired = broken | {"strategy_quantity": 1}
            source.write_bytes(raw + json.dumps(repaired).encode() + b"\n")
            await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["old", "late", "broken"], []])
        self.assertEqual(
            [Path(call.args[1]) for call in replace.call_args_list],
            [following, self.report],
        )

    async def test_late_duplicate_clears_the_only_row_from_an_existing_year(self):
        following = self.report.with_name("close_records_2027.xlsx")
        self.bn.enqueue_trade(
            event("same") | {"confirmed_time": "2027-01-02T10:00:00+08:00"}
        )
        await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(following), [["same"], []])
        self.bn.enqueue_trade(event("same"))
        await self.bn.flush()
        for job in (self.job, HistoryMaintenance((self.bn, self.stock))):
            await job.refresh(TODAY)
            self.assertEqual(self.report_ids(), [["same"], []])
            self.assertEqual(self.report_ids(following), [[], []])

    async def test_restart_defers_deduplication_until_old_file_can_be_read(self):
        prior = self.report.with_name("close_records_2024.xlsx")
        self.bn.enqueue_trade(event("prior") | {"confirmed_time": "2024-06-01T12:00"})
        self.bn.enqueue_trade(event("current"))
        await self.bn.flush()
        await self.job.refresh(TODAY)
        previous = self.report.read_bytes()
        self.bn.enqueue_trade(event("prior"))
        self.bn.enqueue_trade(event("new"))
        await self.bn.flush()
        job = HistoryMaintenance((self.bn, self.stock))
        with (
            self.fail_stat(self.bn.root / "trades/2024-06.jsonl", "open"),
            self.assertLogs(level="ERROR"),
        ):
            await job.refresh(TODAY)
        self.assertEqual(self.report.read_bytes(), previous)
        await job.refresh(TODAY)
        self.assertEqual(self.report_ids(prior), [["prior"], []])
        self.assertEqual(self.report_ids(), [["current", "new"], []])

    async def test_failed_month_read_cannot_move_a_known_execution_to_another_year(
        self,
    ):
        prior = self.report.with_name("close_records_2024.xlsx")
        self.bn.enqueue_trade(event("prior") | {"confirmed_time": "2024-06-01T12:00"})
        self.bn.enqueue_trade(event("current"))
        await self.bn.flush()
        await self.job.refresh(TODAY)
        previous = prior.read_bytes()
        self.bn.enqueue_trade(event("late") | {"confirmed_time": "2024-06-02T12:00"})
        self.bn.enqueue_trade(event("prior"))
        self.bn.enqueue_trade(event("new"))
        await self.bn.flush()
        source = self.bn.root / "trades/2024-06.jsonl"
        for method in ("stat", "open"):
            with self.subTest(method=method):
                with self.fail_stat(source, method), self.assertLogs(level="ERROR"):
                    await self.job.refresh(TODAY)
                self.assertEqual(prior.read_bytes(), previous)
                self.assertEqual(self.report_ids(), [["current", "new"], []])
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(prior), [["prior", "late"], []])
        self.assertEqual(self.report_ids(), [["current", "new"], []])

    async def test_busy_year_retries_without_replacing_successful_year(self):
        prior = self.report.with_name("close_records_2024.xlsx")
        self.bn.enqueue_trade(event("prior") | {"confirmed_time": "2024-06-01T12:00"})
        self.stock.enqueue_trade(event("stock", "AUTOA"))
        await asyncio.gather(self.bn.flush(), self.stock.flush())
        prior.write_bytes(b"previous")
        replace = os.replace

        def busy(src, dst):
            if Path(dst) == prior:
                raise PermissionError("busy")
            replace(src, dst)

        with patch("os.replace", busy), self.assertLogs(level="ERROR"):
            await self.job.refresh(TODAY)
        self.assertEqual(prior.read_bytes(), b"previous")
        self.assertEqual(self.report_ids(), [[], ["stock"]])
        with patch("os.replace", wraps=replace) as retry:
            await self.job.refresh(TODAY)
        self.assertEqual([Path(c.args[1]) for c in retry.call_args_list], [prior])
        self.assertEqual(self.report_ids(prior), [["prior"], []])

    async def test_retry_seals_utc_tail_without_rewriting_unrelated_year(self):
        directory = self.bn.root / "trades"
        directory.mkdir(parents=True)
        raw = event("last") | {"confirmed_time": "2024-12-31T16:00:00Z"}
        (directory / "2024-12.jsonl").write_bytes(json.dumps(raw).encode())
        self.bn.enqueue_trade(event("new"))
        with (
            patch(
                "trading.history.writer._seal_trade_tail", side_effect=PermissionError()
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.bn.flush()
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [["new"], []])
        prior = self.report.with_name("close_records_2025.xlsx")
        self.assertFalse(prior.exists())
        await self.bn.flush()
        with patch("os.replace", wraps=os.replace) as replace:
            await self.job.refresh(TODAY)
        self.assertEqual([Path(c.args[1]) for c in replace.call_args_list], [prior])
        self.assertEqual(self.report_ids(prior), [["last"], []])

    async def test_only_published_closes_trigger_another_report_and_errors_retry(self):
        await self.job.refresh(TODAY)
        with patch("trading.history.maintenance.CloseReports.rebuild") as build:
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
                "trading.history.maintenance.CloseReports.rebuild",
                side_effect=PermissionError(),
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.job.refresh(TODAY)
        self.assertFalse(self.report.exists())
        await self.job.refresh(TODAY)
        self.assertEqual(self.report_ids(), [[], ["stock"]])
        with patch("trading.history.maintenance.CloseReports.rebuild") as build:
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
        with patch("trading.history.maintenance.archive_market_history") as archive:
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
        rebuild = CloseReports.rebuild

        def slow_report(reports):
            count = rebuild(reports)
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise TimeoutError()
            return count

        self.bn.enqueue_trade(event("first"))
        await self.bn.flush()
        with patch(
            "trading.history.maintenance.CloseReports.rebuild",
            autospec=True,
            side_effect=slow_report,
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
