import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

import requests

_logger = logging.getLogger("AutoTrade.BinanceClock")
_NS_PER_MS = 1_000_000
_NS_PER_SECOND = 1_000_000_000
_REFRESH_NS = 10 * 60 * _NS_PER_SECOND
_EXPIRE_NS = 3 * _REFRESH_NS
_COOLDOWN_NS = 5 * _NS_PER_SECOND


@dataclass(frozen=True, slots=True)
class _Sample:
    server_ms: int
    midpoint_ns: int
    generation: int

    def at_ms(self, now_ns: int) -> int:
        return self.server_ms + (now_ns - self.midpoint_ns) // _NS_PER_MS


class BinanceClock:
    def __init__(self, fetch_time: Callable[[], Awaitable[dict[str, object]]]):
        self._fetch_time = fetch_time
        self._lock = asyncio.Lock()
        self._sample: _Sample | None = None
        self._retry_after_ns = 0
        self.signal_revision = 0

    @property
    def generation(self) -> int:
        sample = self._sample
        return sample.generation if sample is not None else 0

    def read(self, instant_ns: int | None = None) -> tuple[int, int]:
        sample = self._sample
        now = time.monotonic_ns()
        instant = now if instant_ns is None else instant_ns
        if sample is None or now - sample.midpoint_ns >= _EXPIRE_NS:
            local = int(time.time() * 1000) - (now - instant) // _NS_PER_MS
            return local, sample.generation if sample else 0
        return sample.at_ms(instant), sample.generation

    def now_ms(self) -> int:
        return self.read()[0]

    def at_ms(self, instant_ns: int) -> int:
        return self.read(instant_ns)[0]

    async def _sample_time(self):
        with suppress(Exception):
            try:
                async with asyncio.timeout(1):
                    data = await self._fetch_time()
            except TimeoutError, requests.Timeout:
                return None, "timeout"
            except ValueError:
                return None, "invalid_response"
            server_ms = data.get("serverTime") if isinstance(data, dict) else None
            if server_ms is None:
                return None, "missing_server_time"
            if type(server_ms) is not int or not 10**12 <= server_ms < 10**13:
                return None, "invalid_server_time"
            return server_ms, None
        return None, "request_error"

    async def sync(self, *, rejected: int | None = None) -> bool:
        """拒单后只有更新了被拒代次的样本才允许重试。"""
        async with self._lock:
            start = time.monotonic_ns()
            sample = self._sample
            fresh = sample is not None and start - sample.midpoint_ns < _REFRESH_NS
            generation = self.generation
            if rejected is None and fresh:
                return True
            if rejected is not None and rejected != generation:
                if not fresh or rejected != generation - 1:
                    return False
                self.signal_revision = generation
                return True
            if start < self._retry_after_ns:
                return False

            server_ms, reason = await self._sample_time()
            end = time.monotonic_ns()
            rtt_ns = end - start
            if server_ms is None or not 0 <= rtt_ns <= _NS_PER_SECOND:
                self._retry_after_ns = end + _COOLDOWN_NS
                _logger.warning(
                    "币安校时失败，未更新时钟样本 reason=%s rtt_ms=%.3f",
                    reason or "rtt_out_of_range",
                    rtt_ns / _NS_PER_MS,
                )
                return False

            # 例行刷新不使在途信号失效；拒单校时或从本机时间恢复时才要求复验。
            recovered = (
                self._retry_after_ns > 0
                if sample is None
                else end - sample.midpoint_ns >= _EXPIRE_NS
            )
            sample = _Sample(server_ms, (start + end) // 2, generation + 1)
            self._sample = sample
            if rejected is not None or recovered:
                self.signal_revision = sample.generation
            if rejected is not None:
                self._retry_after_ns = end + _COOLDOWN_NS
            _logger.info(
                "币安校时 offset_ms=%d rtt_ms=%.3f",
                sample.at_ms(end) - int(time.time() * 1000),
                rtt_ns / _NS_PER_MS,
            )
            return True
