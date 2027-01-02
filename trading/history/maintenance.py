"""单个后台任务从已发布的日志生成报表、归档历史行情，不持有市场扫描锁。"""

import asyncio
import logging
from contextlib import suppress
from datetime import date

from trading.clock import market_time
from trading.history.archive import archive_market_history
from trading.history.report import CloseReports
from trading.history.writer import TradeHistory

logger = logging.getLogger(__name__)


class HistoryMaintenance:
    def __init__(self, histories: tuple[TradeHistory, ...]):
        self.histories = histories
        (logs,) = {history.root.parent for history in histories}
        self._reports = CloseReports(logs)
        self._reported = None
        self._archive_day = None

    async def refresh(self, today: date):
        # 记录开始读取时的版本。写表期间新发布的平仓由下轮处理。
        revisions = tuple(history.close_revision for history in self.histories)
        if self._reported != revisions:
            try:
                await asyncio.to_thread(self._reports.rebuild)
            except Exception:
                logger.exception("部分平仓报表未更新，保留原文件，下轮重试")
            else:
                self._reported = revisions

        if self._archive_day == today:
            return
        self._archive_day = today
        for history in self.histories:
            try:
                directory = history.root / "market"
                await asyncio.to_thread(archive_market_history, directory, today)
            except Exception:
                logger.exception("%s 行情归档失败，次日重试", history.root.name)

    async def run(self, stop: asyncio.Event):
        while not stop.is_set():
            await self.refresh(market_time().date())
            with suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=60)
        await self.refresh(market_time().date())
