import asyncio
import datetime as dt
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.fixtures.history import BN, NOW, held
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import PositionSide
from trading.domain.state import StatePatch
from trading.state.state import TradingState


class HistoryStorageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.json"
        self.path.write_text("{}")
        self.history = self.load().history
        self.root = self.path.parent / "logs" / "autobn"
        self.event = {"execution_id": "original", "confirmed_time": NOW.isoformat()}

    def load(self):
        state = TradingState("AUTOBN", self.path)
        state.load()
        return state

    def check(self, when=NOW, position_id="pos"):
        row = {
            "signal_time": when.isoformat(),
            "position_id": position_id,
            "symbol": BN,
            "price": 100,
        }
        self.history.enqueue_check(
            row, {"oi_5m": {"value": 500, "time_ms": 1798608000000}}
        )

    def read(self, name):
        return [
            json.loads(line) for line in (self.root / name).read_bytes().splitlines()
        ]

    async def test_legacy_recovery_clear_event_removes_recovery_id(self):
        state = self.load()
        state._append_order_event(
            {
                "type": "recovered",
                "symbol": BN,
                "side": "SHORT",
                "position_id": "old-id",
            }
        )
        state._append_order_event(
            {"type": "recovered", "symbol": BN, "side": None, "position_id": None}
        )
        restored = self.load()
        self.assertNotIn((BN, PositionSide.SHORT), restored.snapshot().recovery_ids)

    async def test_if_crash_after_resolution_then_replay_publishes_only_once(self):
        state = self.load()
        state.resolve_order(BN, durable=True, trade=self.event)
        for _ in range(2):
            state = self.load()
            await state.history.flush()
        state.save()
        await self.load().history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])

    async def test_incomplete_tail_and_write_error_keep_every_confirmed_trade_once(
        self,
    ):
        path = self.root / "trades" / "2026-12.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(json.dumps(self.event).encode() + b'\n{"execution_id":"broken')
        extra = dict(self.event, execution_id="new")
        self.history.enqueue_trade(self.event)
        self.history.enqueue_trade(extra)
        with (
            self.assertLogs(level="ERROR"),
            patch("trading.history.writer.os.fsync", side_effect=OSError("disk")),
        ):
            await self.history.flush()
        await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event, extra])
        path.write_text(json.dumps(self.event), encoding="utf-8")
        self.history.enqueue_trade(extra)
        await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event, extra])

    async def test_prior_damage_does_not_prevent_later_fills(self):
        path = self.root / "trades" / "2026-12.jsonl"
        path.parent.mkdir(parents=True)
        original = json.dumps(self.event).encode() + b"\n{unreadable}\n"
        path.write_bytes(original)
        extra = dict(self.event, execution_id="second")
        for _ in range(2):
            history = self.load().history
            history.enqueue_trade(self.event)
            history.enqueue_trade(extra)
            with self.assertLogs(level="ERROR"):
                await history.flush()
        self.assertTrue(path.read_bytes().startswith(original))
        self.assertEqual(
            [json.loads(r) for r in path.read_bytes()[len(original) :].splitlines()],
            [extra],
        )

    async def test_nonfinite_metric_cannot_mask_valid_held_checks(self):
        row = {
            "position_id": "p",
            "symbol": BN,
            "signal_time": NOW.isoformat(),
            "price": 100,
        }
        self.history.enqueue_check(row, {"atr": float("nan"), "oi_5m": {"value": 10.1}})
        self.history.enqueue_check(
            row | {"price": 101}, {"atr": 1.5, "oi_5m": {"value": 10.1}}
        )
        await self.history.flush()
        first, second = self.read("market/2026-12-30.jsonl")
        self.assertIsNone(first["atr"])
        self.assertEqual(first["oi_5m"]["value"], 10.1)
        self.assertEqual((second["price"], second["atr"]), (101, 1.5))

    async def test_archive_exception_does_not_reopen_a_settled_order(self):
        state = self.load()
        order = PreparedOrder(
            TradeIntent(ActionKind.ADD, BN, held(), 91),
            5,
            91,
            100,
            client_order_id="original",
        )
        state.remember_order(order, durable=True)
        with (
            patch.object(
                state.history, "enqueue_trade", side_effect=OSError("offline")
            ),
            self.assertLogs(level="ERROR"),
        ):
            state.resolve_order(BN, durable=True, trade=self.event)
        self.assertIsNone(state.pending_order(BN))
        state.save()
        restored = self.load()
        self.assertIsNone(restored.pending_order(BN))
        await restored.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])

    async def test_bad_extra_archive_value_does_not_block_order_recovery(self):
        state = self.load()
        order = PreparedOrder(
            TradeIntent(ActionKind.ADD, BN, held(), 91),
            5,
            91,
            100,
            client_order_id="original",
        )
        state.remember_order(order, durable=True)
        with self.assertLogs(level="ERROR"):
            state.resolve_order(
                BN, durable=True, trade=dict(self.event, exchange_order_id=object())
            )
        self.assertIsNone(state.pending_order(BN))
        restored = self.load()
        self.assertIsNone(restored.pending_order(BN))
        await restored.history.flush()
        [trade] = self.read("trades/2026-12.jsonl")
        self.assertEqual(trade["execution_id"], "original")
        self.assertIsNone(trade["exchange_order_id"])

    async def test_bad_history_metadata_cannot_block_good_records_or_orders(self):
        self.path.write_text(
            json.dumps(
                {
                    "UNWRITTEN_TRADES": [
                        {"execution_id": "bad", "confirmed_time": "not a date"},
                        {},
                        self.event,
                    ]
                }
            )
        )
        with self.assertLogs(level="ERROR"):
            state = self.load()
            await state.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])
        state.save()
        self.assertEqual(self.load().pending_symbols(), ())

    async def test_failed_market_write_resets_deltas_and_never_holds_up_trade(self):
        self.check()
        self.history.enqueue_trade(self.event)
        self.root.mkdir(parents=True)
        blocked = self.root / "market"
        blocked.write_text("not a directory")
        with self.assertLogs(level="ERROR"):
            await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])
        self.assertEqual(blocked.read_text(), "not a directory")
        blocked.unlink()
        self.check(NOW + dt.timedelta(minutes=1))
        await self.history.flush()
        rows = self.read("market/2026-12-30.jsonl")
        self.assertEqual(rows[0]["oi_5m"]["value"], 500)

    async def test_first_check_per_day_position_and_restart_carries_all_inputs(self):
        tomorrow = NOW + dt.timedelta(days=1)
        self.check()
        self.check(NOW + dt.timedelta(minutes=1))
        self.check(NOW + dt.timedelta(minutes=2), "replacement")
        self.check(tomorrow, "replacement")
        await self.history.flush()
        self.history = self.load().history
        self.check(tomorrow + dt.timedelta(minutes=1), "replacement")
        await self.history.flush()
        self.assertEqual(
            ["oi_5m" in r for r in self.read("market/2026-12-30.jsonl")],
            [True, False, True],
        )
        self.assertEqual(
            ["oi_5m" in r for r in self.read("market/2026-12-31.jsonl")], [True, True]
        )

    async def test_optional_archive_is_not_an_order_recovery_gate(self):
        for invalid in (None, 42, {}):
            with self.subTest(invalid=invalid), self.assertLogs(level="ERROR"):
                self.path.write_text(
                    json.dumps({"UNWRITTEN_TRADES": invalid, "POSITIONS": {}})
                )
                state = self.load()
                self.assertFalse(state.pending_symbols())

    async def test_old_pending_and_position_share_id_without_fabricating_an_open(self):
        state = self.load()
        original = held()
        state.apply(StatePatch(positions=((BN, original),)))
        order = PreparedOrder(
            TradeIntent(ActionKind.ADD, BN, original, 91),
            5,
            91,
            100,
            client_order_id="at-base",
        )
        state.remember_order(order)
        data = state.serialize()
        del data["POSITIONS"][BN]["position_id"]
        pending = data["PENDING_ORDERS"][BN]
        del pending["intent"]["position"]["position_id"]
        pending.pop("signal", None)
        pending.pop("quantity_step", None)
        self.path.write_text(json.dumps(data))
        state = self.load()
        first_id = state.snapshot().positions[BN].position_id
        self.assertEqual(first_id, state.pending_order(BN).intent.position.position_id)
        self.assertEqual(first_id, self.load().snapshot().positions[BN].position_id)
        state.save()
        self.assertEqual(first_id, self.load().snapshot().positions[BN].position_id)
        await state.history.flush()
        self.assertFalse(self.root.exists())

    async def test_cancellation_waits_for_the_inflight_batch(self):
        self.history.enqueue_trade(self.event)
        loop = asyncio.get_running_loop()
        writing = asyncio.Event()
        done = threading.Event()

        def block_flush(_):
            loop.call_soon_threadsafe(writing.set)
            if not done.wait(5):
                raise TimeoutError()

        with patch("trading.history.writer.os.fsync", side_effect=block_flush):
            task = asyncio.create_task(self.history.flush())
            try:
                await asyncio.wait_for(writing.wait(), timeout=2)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    self.assertFalse(task.done())
            finally:
                done.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        await self.history.flush()
        self.assertEqual(self.read("trades/2026-12.jsonl"), [self.event])
