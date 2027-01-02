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
        data = self.strategy.data
        window = int(now.timestamp() // (self.BATCH_WINDOW_MINUTES * 60))
        slot = now.minute % self.BATCH_SLOT_COUNT
        slot_started = False
        try:
            async with asyncio.TaskGroup() as group:
                context, patch = await self.strategy.prepare_cycle(
                    now, self.state.snapshot(), scan_group=group
                )
                self.state.apply(patch)
                if context is None:
                    return
                state = self.state.snapshot()
                pending = self.state.pending_symbols()
                recovery = self.strategy.recovery_candidates()
                priority = dict.fromkeys((*state.positions, *recovery))
                for symbol in pending:
                    priority.pop(symbol, None)
                    data.complete_slot_symbol(symbol)
                tasks = [
                    group.create_task(process(symbol, context)) for symbol in pending
                ]
                request = context.universe_request

                def schedule(symbols):
                    for symbol in symbols:
                        work = self._process_slot_symbol(symbol, context, process)
                        tasks.append(group.create_task(work))

                if request is not None and not request.done() and priority:
                    slot_started = True
                    active = await data.begin_slot(tuple(priority), deadline)
                    schedule(active)
                if request is not None:
                    await request
                candidates = self._candidates(context, state, window, slot)
                if slot_started:
                    assigned = set(active).union(pending)
                    active = tuple(code for code in candidates if code not in assigned)
                    if active:
                        await data.extend_slot(active)
                else:
                    symbols = dict.fromkeys((*candidates, *priority))
                    for symbol in pending:
                        symbols.pop(symbol, None)
                    slot_started = True
                    active = await data.begin_slot(tuple(symbols), deadline)
                schedule(active)
        finally:
            if slot_started:
                await data.end_slot()
        outcomes = Counter(
            t.result() if not t.cancelled() else ScanOutcome.FAILED for t in tasks
        )
        self.logger.info(
            f"扫描完成 window:{window} slot:{slot} 成功:{outcomes[ScanOutcome.PROCESSED]}/{len(tasks)} "
            f"跳过:{outcomes[ScanOutcome.SKIPPED]} 无行情:{outcomes[ScanOutcome.NO_DATA]} "
            f"待确认:{outcomes[ScanOutcome.PENDING]} 失败:{outcomes[ScanOutcome.FAILED]}"
        )

    def _candidates(self, context, state, window, slot):
        if context.exit_only:
            return ()
        if self.window_id != window:
            pool = self.strategy.scan_candidates(state)
            if pool is None:
                return ()
            self.snapshot = tuple(sorted(pool))
            self.window_id = window
        return self.snapshot[slot :: self.BATCH_SLOT_COUNT]

    async def _process_slot_symbol(self, symbol, context, process):
        outcome = await process(symbol, context)
        # 已判断无信号/规则跳过也算本次完成；订单待确认走原pending链，不能重跑信号。
        if outcome in (ScanOutcome.PROCESSED, ScanOutcome.SKIPPED, ScanOutcome.PENDING):
            self.strategy.data.complete_slot_symbol(symbol)
        return outcome
