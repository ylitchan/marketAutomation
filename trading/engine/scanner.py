"""分批复用候选池。先启动原单补查，仅对其余标的订阅行情。"""

import asyncio
from collections import Counter
from enum import Enum


class ScanOutcome(str, Enum):
    PROCESSED = "processed"
    SKIPPED = "skipped"
    NO_DATA = "no_data"
    PENDING = "pending"
    FAILED = "failed"


class MarketScanner:
    BATCH_WINDOW_MINUTES = 5
    BATCH_SLOT_COUNT = 5

    def __init__(self, strategy, state, logger):
        self.strategy = strategy
        self.state = state
        self.logger = logger
        self.window_id = None
        self.snapshot = ()

    async def scan(self, now, deadline, process):
        self.state.retry_snapshot()
        context, patch = await self.strategy.prepare_cycle(now, self.state.snapshot())
        self.state.apply(patch)
        if context is None:
            return
        window = int(now.timestamp() // (self.BATCH_WINDOW_MINUTES * 60))
        slot = now.minute % self.BATCH_SLOT_COUNT
        if not context.exit_only and self.window_id != window:
            self.window_id = window
            self.snapshot = tuple(
                sorted(self.strategy.scan_candidates(self.state.snapshot()))
            )
        candidates = (
            () if context.exit_only else self.snapshot[slot :: self.BATCH_SLOT_COUNT]
        )
        pending = self.state.pending_symbols()
        symbols = dict.fromkeys(
            (
                *candidates,
                *self.state.snapshot().positions,
                *self.strategy.recovery_candidates(),
            )
        )
        for symbol in pending:
            symbols.pop(symbol, None)
            # 上轮未完成的行情也不能重新进入本轮补查任务。
            self.strategy.data.complete_slot_symbol(symbol)
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(process(symbol, context)) for symbol in pending
                ]
                active = await self.strategy.data.begin_slot(tuple(symbols), deadline)
                tasks.extend(
                    group.create_task(
                        self._process_slot_symbol(symbol, context, process)
                    )
                    for symbol in active
                )
        finally:
            await self.strategy.data.end_slot()
        outcomes = Counter(
            t.result() if not t.cancelled() else ScanOutcome.FAILED for t in tasks
        )
        self.logger.info(
            f"扫描完成 window:{window} slot:{slot} 成功:{outcomes[ScanOutcome.PROCESSED]}/{len(tasks)} "
            f"跳过:{outcomes[ScanOutcome.SKIPPED]} 无行情:{outcomes[ScanOutcome.NO_DATA]} "
            f"待确认:{outcomes[ScanOutcome.PENDING]} 失败:{outcomes[ScanOutcome.FAILED]}"
        )

    async def _process_slot_symbol(self, symbol, context, process):
        outcome = await process(symbol, context)
        # 已判断无信号/规则跳过也算本次完成；订单待确认走原pending链，不能重跑信号。
        if outcome in (ScanOutcome.PROCESSED, ScanOutcome.SKIPPED, ScanOutcome.PENDING):
            self.strategy.data.complete_slot_symbol(symbol)
        return outcome
