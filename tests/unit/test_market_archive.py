import os
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from traceback import format_exception
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from trading.history.archive import archive_market_history


class MarketArchiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.market = self.root / "market"
        self.market.mkdir()
        self.today = date(2026, 1, 1)
        self.target = self.market / "2025-09.zip"

    def archive(self):
        archive_market_history(self.market, self.today)

    def write_days(self, days):
        for name, data in days.items():
            (self.market / name).write_bytes(data)

    def assert_files(self, expected):
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.market.iterdir()}, expected
        )

    def assert_zip(self, path, days):
        with ZipFile(path) as archive:
            self.assertCountEqual(archive.namelist(), days)
            for name, data in days.items():
                self.assertEqual(archive.read(name), data)

    def test_calendar_months_across_year_and_exact_daily_bytes(self):
        leap = {"2024-02-29.jsonl": b"\x00\xff\r\n"}
        september = {
            "2025-09-01.jsonl": bytes(range(256)) * 8192 + b"tail",
            "2025-09-30.jsonl": b"",
        }
        recent = {
            f"{day}.jsonl": day.encode()
            for day in (
                "2025-10-01",
                "2025-11-30",
                "2025-12-31",
                "2026-01-01",
                "2026-02-01",
            )
        }
        self.write_days(leap | september | recent)
        self.archive()
        february = self.market / "2024-02.zip"
        self.assert_zip(february, leap)
        self.assert_zip(self.target, september)
        with ZipFile(self.target) as archive:
            self.assertEqual(
                archive.getinfo("2025-09-01.jsonl").compress_type, ZIP_DEFLATED
            )
        self.assert_files(
            recent | {p.name: p.read_bytes() for p in (february, self.target)}
        )
        archive_market_history(self.market, date(2026, 2, 1))
        self.assert_zip(
            self.market / "2025-10.zip", {"2025-10-01.jsonl": b"2025-10-01"}
        )

    def test_missing_directory_and_unrelated_entries_are_untouched(self):
        absent = self.root / "absent" / "market"
        archive_market_history(absent, self.today)
        self.assertFalse(absent.exists())
        trades = self.root / "trades"
        trades.mkdir()
        trade = trades / "2024-02-01.jsonl"
        trade.write_bytes(b"trade")
        other = {
            name: b"ignore"
            for name in (
                "2025-02-29.jsonl",
                "2025-09-31.jsonl",
                "2025-9-01.jsonl",
                "2025-W01-1.jsonl",
                "20250101.jsonl",
                "2025-03-19.JSONL",
                "2025-09.jsonl",
                "2025-03-02.jsonl.tmp",
                "2025-04.zip",
            )
        }
        self.write_days(other)
        folder = self.market / "2025-05-01.jsonl"
        folder.mkdir()
        self.archive()
        archive_market_history(trades, self.today)
        self.assertTrue(folder.is_dir())
        self.assertEqual(trade.read_bytes(), b"trade")
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.market.iterdir() if p.is_file()},
            other,
        )

    def test_non_market_directories_are_untouched(self):
        for directory in (self.root / "backup", self.root / "Trades" / "market"):
            with self.subTest(directory=directory):
                directory.mkdir(parents=True)
                day = directory / "2025-09-01.jsonl"
                day.write_bytes(b"not market data")
                archive_market_history(directory, self.today)
                self.assertEqual(list(directory.iterdir()), [day])
                self.assertEqual(day.read_bytes(), b"not market data")

    def test_hard_links_are_not_archived_or_replaced(self):
        outside = self.root / "outside"
        outside.write_bytes(b"unmanaged")
        source = self.market / "2025-07-01.jsonl"
        previous = self.root / "outside.zip"
        with ZipFile(previous, "w") as archive:
            archive.writestr("2025-09-02.jsonl", b"old")
        try:
            source.hardlink_to(outside)
            self.target.hardlink_to(previous)
        except OSError as exc:
            self.skipTest(f"本机无法创建硬链接 {exc}")
        day = self.market / "2025-09-01.jsonl"
        day.write_bytes(b"new")
        with self.assertRaises(OSError):
            self.archive()
        self.assertTrue(source.samefile(outside))
        self.assertFalse((self.market / "2025-07.zip").exists())
        self.assertTrue(self.target.samefile(previous))
        self.assert_zip(previous, {"2025-09-02.jsonl": b"old"})
        self.assertEqual(day.read_bytes(), b"new")

    def test_links_cannot_redirect_reads_or_publication(self):
        outside = self.root / "outside"
        outside.write_bytes(b"untouched")
        source = self.market / "2025-09-02.jsonl"
        alias = self.root / "alias" / "market"
        alias.parent.mkdir()
        try:
            source.symlink_to(outside)
            alias.symlink_to(self.market, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"本机无法创建符号链接 {exc}")
        self.archive()
        self.assertTrue(source.is_symlink())
        self.assertFalse(self.target.exists())
        day = self.market / "2025-09-01.jsonl"
        day.write_bytes(b"data")
        archive_market_history(alias, self.today)
        self.assertTrue(day.exists())
        nested = self.market / "market"
        nested.mkdir()
        (nested / day.name).write_bytes(b"data")
        archive_market_history(alias / "market", self.today)
        self.assertEqual((nested / day.name).read_bytes(), b"data")
        self.target.symlink_to(outside)
        with self.assertRaises(OSError):
            self.archive()
        self.assertTrue(self.target.is_symlink())
        self.assertEqual(day.read_bytes(), b"data")
        self.assertEqual(outside.read_bytes(), b"untouched")

    def test_merge_and_retry_do_not_duplicate_or_drop_days(self):
        old = {"2025-09-01.jsonl": b"one", "2025-09-02.jsonl": b"two"}
        self.write_days(old)
        self.archive()
        extra = {"2025-09-03.jsonl": b"three"}
        self.write_days({"2025-09-01.jsonl": b"one"} | extra)
        self.archive()
        self.assert_zip(self.target, old | extra)
        blob = self.target.read_bytes()
        self.write_days(extra)
        self.archive()
        self.archive()
        self.assert_files({self.target.name: blob})

    def test_failed_months_are_reported_after_archiving_other_months_and_retry(self):
        broken = self.market / "2025-06.zip"
        broken.write_bytes(b"invalid")
        conflict = self.market / "2025-08.zip"
        with ZipFile(conflict, "w") as archive:
            archive.writestr("2025-08-01.jsonl", b"before")
        original = conflict.read_bytes()
        june = {"2025-06-01.jsonl": b"june"}
        july = {"2025-07-01.jsonl": b"july"}
        august = {"2025-08-01.jsonl": b"after", "2025-08-02.jsonl": b"new"}
        september = {"2025-09-01.jsonl": b"september"}
        self.write_days(june | july | august | september)

        with self.assertRaises(ExceptionGroup) as caught:
            self.archive()
        self.assertCountEqual(
            [type(exc) for exc in caught.exception.exceptions], [BadZipFile, ValueError]
        )
        report = "".join(format_exception(caught.exception))
        self.assertIn(broken.name, report)
        self.assertIn(conflict.name, report)
        middle = self.market / "2025-07.zip"
        self.assert_zip(middle, july)
        self.assert_zip(self.target, september)
        done = {p.name: p.read_bytes() for p in (middle, self.target)}
        self.assert_files(
            done | june | august | {broken.name: b"invalid", conflict.name: original}
        )

        august["2025-08-01.jsonl"] = b"before"
        (self.market / "2025-08-01.jsonl").write_bytes(b"before")
        with self.assertRaises(BadZipFile):
            self.archive()
        self.assert_zip(conflict, august)
        done[conflict.name] = conflict.read_bytes()
        self.assert_files(done | june | {broken.name: b"invalid"})

        broken.unlink()
        self.archive()
        self.assert_zip(broken, june)
        self.assert_files(done | {broken.name: broken.read_bytes()})

    def test_conflict_preserves_all_sources_and_previous_archive(self):
        with ZipFile(self.target, "w") as archive:
            archive.writestr("2025-09-01.jsonl", b"ok")
            archive.writestr("2025-09-02.jsonl", b"before")
        days = {
            "2025-09-01.jsonl": b"ok",
            "2025-09-02.jsonl": b"after!",
        }
        old = self.target.read_bytes()
        for extra in ({}, {"2025-09-03.jsonl": b"new"}):
            with self.subTest(extra=extra):
                self.write_days(days | extra)
                with self.assertRaises(ValueError):
                    self.archive()
                self.assert_files(days | extra | {self.target.name: old})

    def test_broken_archive_or_damaged_unrelated_member_blocks_cleanup(self):
        days = {"2025-09-02.jsonl": b"ok"}
        self.write_days(days)
        with ZipFile(self.target, "w") as archive:
            archive.writestr("2025-09-01.jsonl", b"original")
            archive.writestr("2025-09-02.jsonl", b"ok")
        corrupt = self.target.read_bytes().replace(b"original", b"damaged!")
        for blob in (b"not a zip", corrupt):
            with self.subTest(size=len(blob)):
                self.target.write_bytes(blob)
                with self.assertRaises(BadZipFile):
                    self.archive()
                self.assert_files(days | {self.target.name: blob})

    def test_verify_reopened_bytes_not_just_crc(self):
        days = {"2025-09-01.jsonl": b"good"}
        self.write_days(days)
        other = self.root / "other.zip"
        with ZipFile(other, "w") as archive:
            archive.writestr("2025-09-01.jsonl", b"oops")

        def substitute(fd):
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, other.read_bytes())

        with patch("os.fsync", side_effect=substitute), self.assertRaises(ValueError):
            self.archive()
        self.assert_files(days)

    def test_memory_exhaustion_stops_the_batch(self):
        days = {"2025-07-01.jsonl": b"july", "2025-09-01.jsonl": b"september"}
        self.write_days(days)
        with patch("os.fsync", side_effect=MemoryError), self.assertRaises(MemoryError):
            self.archive()
        self.assert_files(days)

    def test_failed_flush_or_replace_preserves_previous_archive_for_retry(self):
        old = {"2025-09-01.jsonl": b"one"}
        self.write_days(old)
        self.archive()
        new = {"2025-09-02.jsonl": b"two"}
        self.write_days(new)
        before = new | {self.target.name: self.target.read_bytes()}
        for operation in ("os.fsync", "os.replace"):
            with self.subTest(operation=operation):
                with patch(operation, side_effect=OSError), self.assertRaises(OSError):
                    self.archive()
                self.assert_files(before)
        self.archive()
        self.assert_zip(self.target, old | new)

    def test_cleanup_never_removes_a_changed_day(self):
        days = {"2025-09-01.jsonl": b"one", "2025-09-02.jsonl": b"two"}
        self.write_days(days)
        unlink = Path.unlink

        def change_next(path, *args, **kwargs):
            unlink(path, *args, **kwargs)
            for pending in self.market.glob("*.jsonl"):
                pending.write_bytes(b"new")

        with patch.object(Path, "unlink", change_next), self.assertRaises(ValueError):
            self.archive()
        self.assert_zip(self.target, days)
        self.assertEqual(
            [p.read_bytes() for p in self.market.glob("*.jsonl")], [b"new"]
        )

    def test_retry_after_partial_cleanup(self):
        days = {"2025-09-01.jsonl": b"one", "2025-09-02.jsonl": b"two"}
        self.write_days(days)
        unlink = Path.unlink
        removed = []

        def interrupt(path, *args, **kwargs):
            if path.name in days:
                self.assert_zip(self.target, days)
                if removed:
                    raise PermissionError(path)
                removed.append(path.name)
            unlink(path, *args, **kwargs)

        with (
            patch.object(Path, "unlink", interrupt),
            self.assertRaises(PermissionError),
        ):
            self.archive()
        self.assertEqual(len(removed), 1)
        blob = self.target.read_bytes()
        self.assert_files(
            {self.target.name: blob}
            | {k: v for k, v in days.items() if k not in removed}
        )
        self.archive()
        self.assert_files({self.target.name: blob})
        self.assert_zip(self.target, days)
