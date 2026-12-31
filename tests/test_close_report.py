import json
import os
import tempfile
import unittest
from contextlib import closing
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from openpyxl import load_workbook

from close_report import rebuild_close_report

COLUMNS = (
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
CLOSE = {
    "action": "CLOSE",
    "market": "AUTOBN",
    "execution_id": "=1+2",
    "confirmed_time": "2026-11-09T20:01:02.345Z",
    "symbol": "TESTUSDT",
    "position_side": "SHORT",
    "close_entry_price": 100,
    "entry_price": 105,
    "signal_price": 90,
    "fill_price": 89.5,
    "strategy_quantity": 2.5,
    "quantity": 2,
    "order_quantity": 3,
    "order_close_ratio": 0.7,
    "requested_close_ratio": 0.5,
    "before": {"strategy": "BZ,DCA*2"},
    "strategy": "BD",
    "close_reason": "=外部依据",
    "long_short_ratio": "1.2000",
    "basis_rate": "-0.1234%",
}


def line(event):
    return json.dumps(event, ensure_ascii=False).encode() + b"\n"


class CloseReportTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.legacy = root / "close_records.xlsx"
        self.logs = root / "logs"
        self.report = self.logs / "close_records.xlsx"
        self.source = self.logs / "autobn/trades/2026-11.jsonl"
        self.source.parent.mkdir(parents=True)

    def test_strategy_prices_sides_and_text_by_market(self):
        self.legacy.write_bytes(b"manual")
        self.report.write_bytes(b"broken generated file")
        self.source.write_bytes(line(CLOSE) * 2)
        earlier = self.source.with_name("2026-10.jsonl")
        earlier.write_bytes(line({"action": "OPEN"}) + line({"action": "ADD"}))
        self.source.with_name("2026-12.jsonl").write_bytes(line(CLOSE))
        self.source.with_name("2026-12-01.jsonl").write_bytes(b"not monthly\n")
        stock = self.logs / "autoa/trades/2026-11.jsonl"
        stock.parent.mkdir(parents=True)
        stock.write_bytes(
            line(
                CLOSE
                | {
                    "market": "AUTOA",
                    "confirmed_time": "2026-11-11T09:30:59+08:00",
                    "name": "=测试",
                    "symbol": "000001",
                    "position_side": "LONG",
                    "strategy_quantity": 200,
                    "order_close_ratio": 1,
                    "before": None,
                    "strategy": "N,DCA",
                    "long_short_ratio": None,
                    "basis_rate": None,
                    "close_reason": "#N/A",
                    "fill_price": 90,
                }
            )
        )
        for _ in range(2):
            self.assertEqual(rebuild_close_report(self.logs), 2)
            with closing(load_workbook(self.report)) as book:
                self.assertEqual(book.sheetnames, ["币安期货", "A股"])
                self.assertEqual(
                    list(book["币安期货"].values),
                    [
                        COLUMNS,
                        (
                            "2026-11-10 04:01:02",
                            "TESTUSDT",
                            "SHORT",
                            100,
                            90,
                            2.5,
                            25,
                            "10.00%",
                            "70.00%",
                            "BZ,DCA*2",
                            "=外部依据",
                            "1.2000",
                            "-0.1234%",
                            "=1+2",
                        ),
                    ],
                )
                self.assertEqual(
                    list(book["A股"].values),
                    [
                        COLUMNS,
                        (
                            "2026-11-11 09:30:59",
                            "=测试 000001",
                            "LONG",
                            100,
                            90,
                            200,
                            -2000,
                            "-10.00%",
                            "100.00%",
                            "N,DCA",
                            "#N/A",
                            None,
                            None,
                            "=1+2",
                        ),
                    ],
                )
                for name, addresses in [
                    ("币安期货", ("K2", "N2")),
                    ("A股", ("B2", "K2", "N2")),
                ]:
                    for address in addresses:
                        self.assertEqual(book[name][address].data_type, "s")
        self.assertEqual(self.legacy.read_bytes(), b"manual")

    def test_legacy_quantities_and_appending_tail_are_read_only(self):
        old = CLOSE.copy()
        del old["strategy_quantity"]
        unknown = old | {"execution_id": "00002", "quantity": None, "fill_price": None}
        incomplete = line(old) + line(unknown).rstrip(b"\n")
        self.source.write_bytes(incomplete)
        self.assertEqual(rebuild_close_report(self.logs), 1)
        self.assertEqual(self.source.read_bytes(), incomplete)
        self.report.unlink()
        appended = incomplete + b'\n{"symbol":"\xe4\xb8'
        self.source.write_bytes(appended)
        self.assertEqual(rebuild_close_report(self.logs), 2)
        self.assertEqual(self.source.read_bytes(), appended)
        with closing(load_workbook(self.report)) as book:
            rows = list(book["币安期货"].values)
            self.assertEqual(rows[1][4:7], (90, 2, 20))
            self.assertEqual(rows[2][4:7], (90, 3, 30))
            self.assertEqual(rows[2][-1], "00002")
            self.assertEqual(list(book["A股"].values), [COLUMNS])

    def test_unfinished_prior_month_preserves_report_until_sealed(self):
        first = line(CLOSE)
        last = line(CLOSE | {"execution_id": "last"})
        self.source.write_bytes(first + last)
        self.assertEqual(rebuild_close_report(self.logs), 2)
        previous = self.report.read_bytes()
        self.source.with_name("2026-12.jsonl").write_bytes(
            line(
                CLOSE
                | {"execution_id": "next", "confirmed_time": "2026-12-01T01:00:00Z"}
            )
        )
        for tail in (last.rstrip(b"\n"), b'{"symbol":"\xe4\xb8'):
            with self.subTest(tail=tail):
                self.source.write_bytes(first + tail)
                with self.assertRaises(ValueError):
                    rebuild_close_report(self.logs)
                self.assertEqual(self.report.read_bytes(), previous)
                self.assertEqual(self.source.read_bytes(), first + tail)
        self.source.write_bytes(first + last)
        self.assertEqual(rebuild_close_report(self.logs), 3)
        with closing(load_workbook(self.report)) as book:
            self.assertEqual(
                [cell.value for cell in book["币安期货"]["N"][1:]],
                ["=1+2", "last", "next"],
            )

    def test_no_published_closes_leaves_existing_report_alone(self):
        self.assertEqual(rebuild_close_report(self.logs), 0)
        self.assertFalse(self.report.exists())
        self.report.write_bytes(b"previous")
        for data in (b"", b'{"partial":', line({"action": "OPEN"})):
            self.source.write_bytes(data)
            self.assertEqual(rebuild_close_report(self.logs), 0)
            self.assertEqual(self.report.read_bytes(), b"previous")

    def test_bad_complete_line_even_on_duplicate_preserves_report(self):
        invalid = [b"{\n", b"\xff\n", b"\n", b"[]\n", b"{}\n"]
        for key, value in (
            ("market", "AUTOA"),
            ("execution_id", " "),
            ("symbol", ""),
            ("confirmed_time", "not a date"),
            ("confirmed_time", "2026-11-09"),
            ("position_side", "BOTH"),
            ("signal_price", float("nan")),
            ("close_entry_price", 0),
            ("strategy_quantity", None),
            ("strategy_quantity", False),
            ("order_close_ratio", 1.1),
            ("before", []),
            ("close_reason", {}),
            ("close_reason", "\x00"),
        ):
            invalid.append(line(CLOSE | {key: value}))
        legacy = CLOSE.copy()
        del legacy["strategy_quantity"]
        invalid.append(line(legacy | {"quantity": None, "order_quantity": None}))
        for bad in invalid:
            with self.subTest(bad=bad):
                self.report.write_bytes(b"previous")
                data = line(CLOSE) + bad
                self.source.write_bytes(data)
                with self.assertRaises(ValueError):
                    rebuild_close_report(self.logs)
                self.assertEqual(self.report.read_bytes(), b"previous")
                self.assertEqual(self.source.read_bytes(), data)

    def test_unreadable_other_market_cannot_publish_partial_report(self):
        self.source.write_bytes(line(CLOSE))
        self.report.write_bytes(b"previous")
        (self.logs / "autoa/trades/2026-11.jsonl").mkdir(parents=True)
        with self.assertRaises(OSError):
            rebuild_close_report(self.logs)
        self.assertEqual(self.report.read_bytes(), b"previous")

    def test_failed_worksheet_zip_write_leaves_no_temps_and_allows_retry(self):
        self.source.write_bytes(line(CLOSE))
        self.assertEqual(rebuild_close_report(self.logs), 1)
        previous = self.report.read_bytes()
        self.source.write_bytes(line(CLOSE) + line(CLOSE | {"execution_id": "new"}))
        (self.logs / "openpyxl.unrelated").write_bytes(b"unrelated")
        before = set(self.logs.iterdir())
        zip_open = ZipFile.open

        def fail_second_sheet(archive, name, mode="r", *args, **kwargs):
            member = getattr(name, "filename", name)
            if mode == "w" and member == "xl/worksheets/sheet2.xml":
                raise OSError("disk full")
            return zip_open(archive, name, mode, *args, **kwargs)

        with (
            patch(
                "openpyxl.worksheet._writer.NamedTemporaryFile",
                partial(tempfile.NamedTemporaryFile, dir=self.logs),
            ),
            patch.object(ZipFile, "open", fail_second_sheet),
        ):
            for _ in range(2):
                with self.assertRaises(OSError):
                    rebuild_close_report(self.logs)
                self.assertEqual(self.report.read_bytes(), previous)
                self.assertEqual(set(self.logs.iterdir()), before)
        self.assertEqual(rebuild_close_report(self.logs), 2)
        with closing(load_workbook(self.report)) as book:
            self.assertEqual(
                [cell.value for cell in book["币安期货"]["N"][1:]], ["=1+2", "new"]
            )

    def test_failed_flush_and_busy_target_preserve_report_and_allow_retry(self):
        self.source.write_bytes(line(CLOSE))
        self.report.write_bytes(b"previous")
        before = set(self.logs.iterdir())
        busy = (
            self.report.open("rb")
            if os.name == "nt"
            else patch("os.replace", side_effect=PermissionError("busy"))
        )
        with busy, self.assertRaises(PermissionError):
            rebuild_close_report(self.logs)
        self.assertEqual(self.report.read_bytes(), b"previous")
        self.assertEqual(set(self.logs.iterdir()), before)
        with patch("os.fsync", side_effect=OSError("disk")), self.assertRaises(OSError):
            rebuild_close_report(self.logs)
        self.assertEqual(self.report.read_bytes(), b"previous")
        self.assertEqual(set(self.logs.iterdir()), before)
        self.assertEqual(rebuild_close_report(self.logs), 1)
        with closing(load_workbook(self.report)) as book:
            self.assertEqual(book["币安期货"]["N2"].value, "=1+2")
