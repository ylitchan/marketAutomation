"""单写者按上海自然月归档已结束的行情日文件。"""

import os
import stat
from collections import defaultdict
from datetime import date
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

_BLOCK = 1024 * 1024


def _day(name: str) -> date | None:
    if not name.endswith(".jsonl"):
        return None
    try:
        day = date.fromisoformat(name[:-6])
    except ValueError:
        return None
    # fromisoformat 也接受紧凑日期和 ISO 周日期。
    return day if name == f"{day}.jsonl" else None


def _compare(archive: ZipFile, name: str, original: BinaryIO) -> None:
    with archive.open(name) as member:
        while True:
            block = original.read(_BLOCK)
            if member.read(_BLOCK) != block:
                raise ValueError(f"归档内容与原文件不一致: {name}")
            if not block:
                return


def _is_single_link_file(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _verify_day(archive: ZipFile, path: Path) -> None:
    if not _is_single_link_file(path):
        raise OSError(f"行情原文件已变化: {path}")
    with path.open("rb") as source:
        _compare(archive, path.name, source)


def _existing(target: Path, days: dict[str, Path]) -> set[str]:
    if not _is_single_link_file(target):
        raise OSError(f"归档目标不是独立普通文件: {target}")
    names = set()
    # 不能直接用追加模式探测旧包，zipfile 会把坏包视为可追加的普通文件。
    with ZipFile(target) as archive:
        for entry in archive.infolist():
            name = entry.orig_filename
            if (
                not _day(name)
                or name[:7] != target.stem
                or name in names
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise BadZipFile(f"{target} 含非法或重复条目: {name!r}")
            names.add(name)
        for name in names & days.keys():
            _verify_day(archive, days[name])
        # 仅需清理时不会生成临时包，也要检查已经没有原文的旧条目。
        if names > days.keys() and (bad := archive.testzip()) is not None:
            raise BadZipFile(f"{target} 中的 {bad} 已损坏")
    return names


def _publish(target: Path, days: dict[str, Path], existing: set[str]) -> None:
    with NamedTemporaryFile(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete_on_close=False,
    ) as temp:
        if existing:
            with target.open("rb") as previous:
                copyfileobj(previous, temp)
        with ZipFile(
            temp, "a" if existing else "w", ZIP_DEFLATED, strict_timestamps=False
        ) as archive:
            for name in sorted(days.keys() - existing):
                archive.write(days[name], name)
        temp.flush()
        os.fsync(temp.fileno())
        temp.close()

        with ZipFile(temp.name) as staged:
            if sorted(staged.namelist()) != sorted(existing | days.keys()):
                raise BadZipFile(f"{target} 的归档条目不匹配")
            if existing:
                with ZipFile(target) as previous:
                    for name in existing:
                        with previous.open(name) as source:
                            _compare(staged, name, source)
            for path in days.values():
                _verify_day(staged, path)
        os.replace(temp.name, target)


def _archive_month(target: Path, candidates: list[Path], has_archive: bool) -> None:
    days = {p.name: p for p in candidates if _is_single_link_file(p)}
    if not days:
        return
    if has_archive:
        existing = _existing(target, days)
    elif target.exists(follow_symlinks=False):
        raise FileExistsError(target)
    else:
        existing = set()
    if days.keys() - existing:
        _publish(target, days, existing)
    with ZipFile(target) as published:
        for path in days.values():
            _verify_day(published, path)
            path.unlink()


def archive_market_history(directory: Path, today: date) -> None:
    """按上海日期保留当月和前三个自然月。各月独立归档，最后报告失败月份。"""
    if directory.name != "market":
        return
    for part in (*reversed(directory.parents), directory):
        if part.name.casefold() == "trades" or part.is_symlink() or part.is_junction():
            return
    if not directory.is_dir():
        return
    cutoff = today.year * 12 + today.month - 3
    months: dict[str, list[Path]] = defaultdict(list)
    archives = set()
    for path in directory.iterdir():
        if path.name.endswith(".zip"):
            archives.add(path.name)
        elif (day := _day(path.name)) and day.year * 12 + day.month < cutoff:
            months[path.name[:7]].append(path)

    failures = []
    for month, candidates in sorted(months.items()):
        target = directory / f"{month}.zip"
        try:
            _archive_month(target, candidates, target.name in archives)
        except Exception as exc:
            if isinstance(exc, MemoryError):
                raise
            exc.add_note(f"行情归档失败: {target}")
            failures.append(exc)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ExceptionGroup("多个月份行情归档失败", failures)
