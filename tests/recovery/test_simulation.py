import datetime as dt
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from tests.fixtures.history import NOW, A, HistoryCase, bars, stock_position
from trading.domain.observation import Observation
from trading.domain.order import ActionKind, AshareIntent
from trading.domain.position import OrderSide, StrategyTag
from trading.markets.base import MarketContext
from trading.state import journal as journal_io
from trading.state.state import TradingState


class SimulationTests(HistoryCase):
    async def test_simulation_journal_failure_never_publishes_an_uncommitted_fill(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        intent = AshareIntent(ActionKind.ADD, A, pos, 90, 10, trading_day=20261230)
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertRaises(OSError),
        ):
            await self.engine.execute_action(intent, MarketContext(NOW))
        self.assertEqual(self.state.snapshot().positions[A], pos)
        await self.flush()
        self.start("AUTOA")
        self.assertEqual(self.state.snapshot().positions[A], pos)
        self.assertFalse(self.rows("trades") or self.state.pending_symbols())
        self.notifications.send.assert_not_awaited()

    async def test_bad_simulated_confirmation_does_not_consume_position_or_journal(
        self,
    ):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        before = self.path.read_bytes()
        self.assertTrue(
            await self.engine.execute_action(
                AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
                MarketContext(NOW),
            )
        )
        journal = Path(self.state.journal.filename)
        entry = json.loads(journal.read_bytes())
        entry["trade"]["confirmed_time"] = "bad"
        journal.write_bytes(json.dumps(entry).encode() + b"\n")
        damaged = journal.read_bytes()
        restored = TradingState("AUTOA", self.path)
        with self.assertLogs(level="ERROR"), self.assertRaises(ValueError):
            restored.load()
        restored.save()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(journal.read_bytes(), damaged)
        self.assertFalse(self.rows("trades"))

    async def test_simulation_close_error_after_sync_is_not_another_sell(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        journal = Path(self.state.journal.filename)

        @contextmanager
        def fail_at_close(*args, **kwargs):
            with open(*args, **kwargs) as stream:
                yield stream
            raise OSError("after sync")

        with (
            patch.object(journal_io, "open", create=True, side_effect=fail_at_close),
            self.assertLogs(level="ERROR"),
        ):
            self.assertTrue(
                await self.engine.execute_action(
                    AshareIntent(
                        ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230
                    ),
                    MarketContext(NOW),
                )
            )
        self.assertTrue(journal.exists())
        self.assertNotIn(A, self.state.snapshot().positions)
        self.start("AUTOA")
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual((row["action"], row["quantity"]), ("CLOSE", 100))

    async def test_corrupt_simulated_fill_cannot_change_or_compact_state(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        before = self.path.read_bytes()
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        journal = Path(self.state.journal.filename)
        original = json.loads(journal.read_bytes())
        for field, value in (
            ("confirmed_time", "2026-12-31"),
            ("quantity", None),
            ("position_id", ""),
            ("strategy_quantity", -2),
            ("action", "ADD"),
            ("fill_price", 0),
            ("position_side", "SHORT"),
            ("order_close_ratio", None),
        ):
            with self.subTest(field=field):
                event = original | {"trade": original["trade"] | {field: value}}
                data = json.dumps(event).encode() + b"\n"
                journal.write_bytes(data)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(journal.read_bytes(), data)
                self.assertFalse(state.history.unwritten)

    async def test_simulated_snapshot_pending_validation_is_as_strict_as_replay(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        self.state.save()
        saved = json.loads(self.path.read_bytes())
        for invalid in ("invalid", "2026-12-31"):
            with self.subTest(invalid=invalid):
                saved["UNWRITTEN_TRADES"][0]["confirmed_time"] = invalid
                data = json.dumps(saved).encode()
                self.path.write_bytes(data)
                restored = TradingState("AUTOA", self.path)
                if invalid == "invalid":
                    with self.assertLogs(level="ERROR"), self.assertRaises(ValueError):
                        restored.load()
                else:
                    with self.assertRaises(ValueError):
                        restored.load()
                restored.save()
                self.assertEqual(self.path.read_bytes(), data)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_close_rejects_bad_report_data_in_journal_and_snapshot(
        self,
    ):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        original = self.path.read_bytes()
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        trade = event["trade"]
        for field, value in (
            ("close_entry_price", 80),
            ("entry_price", 80),
            ("name", None),
            ("name", " "),
            ("before", []),
            ("before", None),
            ("name", "坏\x00名称"),
            ("execution_id", " "),
            ("close_reason", "\x00"),
            ("basis_rate", "x" * 32768),
            ("name", "x" * 32767),
            ("before", trade["before"] | {"entry_price": 80}),
            ("before", trade["before"] | {"strategy": 4}),
            ("close_reason", {}),
            ("order_quantity", 200),
            ("order_close_ratio", 0.5),
            ("close_status", "partial"),
        ):
            damaged = trade | {field: value}
            for source in ("snapshot", "journal"):
                with self.subTest(field=field, source=source, sample=str(value)[:30]):
                    if source == "snapshot":
                        saved = json.dumps(
                            snapshot | {"UNWRITTEN_TRADES": [damaged]}
                        ).encode()
                        line = b""
                    else:
                        saved = original
                        line = json.dumps(event | {"trade": damaged}).encode() + b"\n"
                    self.path.write_bytes(saved)
                    journal.write_bytes(line)
                    restored = TradingState("AUTOA", self.path)
                    with self.assertRaises(ValueError):
                        restored.load()
                    restored.save()
                    self.assertEqual(self.path.read_bytes(), saved)
                    self.assertEqual(journal.read_bytes(), line)
                    self.assertFalse(restored.history.unwritten)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_close_replay_requires_original_cost_and_cooldown(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        saved = self.path.read_bytes()
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        journal = Path(self.state.journal.filename)
        raw = journal.read_bytes()
        event = json.loads(raw)
        prior = event["trade"]["before"]
        changed_cost = event["trade"] | {
            "before": prior | {"entry_price": 80},
            "entry_price": 80,
            "close_entry_price": 80,
        }
        obs = event["observation"]
        for delta in (
            {"trade": changed_cost},
            {"observation": None},
            {"observation": obs | {"reopen_pending_date": None}},
            {"observation": obs | {"reopen_pending_date": "2026-12-29"}},
            {"observation": obs | {"strategy": ["BZ", "N"]}},
        ):
            with self.subTest(change=delta):
                invalid = json.dumps(event | delta).encode() + b"\n"
                journal.write_bytes(invalid)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), saved)
                self.assertEqual(journal.read_bytes(), invalid)
                self.assertFalse(state.history.unwritten)
        journal.write_bytes(raw)
        self.start("AUTOA")
        self.assertEqual(
            self.state.snapshot().observations[A].reopen_pending_date, "2026-12-30"
        )
        await self.flush()
        self.assertEqual(self.report_rows()[0]["平仓盈亏(USDT/CNY)"], -1000)

    async def test_simulated_close_for_different_id_cannot_delete_saved_position(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        saved = self.path.read_bytes()
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        event["trade"]["position_id"] = "p2"
        data = json.dumps(event).encode() + b"\n"
        journal.write_bytes(data)
        restored = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            restored.load()
        restored.save()
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertEqual(journal.read_bytes(), data)
        self.assertFalse(restored.history.unwritten)

    async def test_simulation_conflicting_execution_id_does_not_compact_snapshot(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        self.state.save()
        data = json.loads(self.path.read_bytes())
        rows = data["UNWRITTEN_TRADES"]
        rows.append(rows[0] | {"position_id": "another"})
        invalid = json.dumps(data).encode()
        self.path.write_bytes(invalid)
        state = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(self.path.read_bytes(), invalid)
        self.assertFalse(self.rows("trades"))

    async def test_simulated_full_close_must_account_for_all_shares(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        await self.engine.execute_action(
            AshareIntent(ActionKind.CLOSE, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        event["trade"].update(order_quantity=1, quantity=1, strategy_quantity=1)
        invalid = json.dumps(event).encode() + b"\n"
        journal.write_bytes(invalid)
        state = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(journal.read_bytes(), invalid)
        self.assertFalse(state.history.unwritten)

    async def test_simulated_position_must_match_add_fill_before_replay(self):
        self.start("AUTOA")
        pos = stock_position()
        self.seed(pos, A)
        self.state.save()
        await self.engine.execute_action(
            AshareIntent(ActionKind.ADD, A, pos, 90, 10, trading_day=20261230),
            MarketContext(NOW),
        )
        journal = Path(self.state.journal.filename)
        original = json.loads(journal.read_bytes())
        for key, value in (
            ("entry_price", 2345),
            ("strategy", []),
            ("position_side", "SHORT"),
            ("stop_loss", 1),
        ):
            with self.subTest(key=key):
                event = original | {"position": original["position"] | {key: value}}
                invalid = json.dumps(event).encode() + b"\n"
                journal.write_bytes(invalid)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(journal.read_bytes(), invalid)
                self.assertFalse(state.history.unwritten)

    async def test_simulated_missing_volume_guard_round_trips_without_inventing_a_stop(
        self,
    ):
        self.start("AUTOA")
        pos = stock_position(date=20261230, guard=None)
        entry = AshareIntent(ActionKind.OPEN, A, pos, 100, 10, trading_day=20261230)
        self.assertTrue(await self.engine.execute_action(entry, MarketContext(NOW)))
        self.start("AUTOA")
        self.state.save()
        self.start("AUTOA")
        await self.flush()
        [trade] = self.rows("trades")
        self.assertIsNone(trade["volume_threshold"])
        active = self.state.snapshot().positions[A]
        self.assertEqual(active.position_id, pos.position_id)
        decision = await self.engine.strategy.manage_position(
            A, bars(), self.state.snapshot(), MarketContext(NOW + dt.timedelta(days=1))
        )
        self.assertIsNotNone(decision.inputs)
        self.assertIsNone(decision.intent)

    async def test_simulated_events_and_position_survive_restart_before_daily_save(
        self,
    ):
        self.start("AUTOA")
        obs = Observation(
            name="测试",
            price=100,
            timestamp=NOW.timestamp(),
            side=OrderSide.BUY,
            strategy=(StrategyTag.BZ,),
        )
        pos = stock_position(date=20261228)
        for days_ago, action, price, quantity in [
            (2, ActionKind.OPEN, 100, 100),
            (1, ActionKind.ADD, 90, 100),
            (0, ActionKind.CLOSE, 85, 200),
        ]:
            context = MarketContext(NOW - dt.timedelta(days=days_ago))
            intent = AshareIntent(
                action,
                A,
                pos,
                price,
                10,
                observation=obs,
                trading_day=context.trading_day,
            )
            self.assertTrue(await self.engine.execute_action(intent, context))
            self.start("AUTOA")
            await self.flush()
            self.assertFalse(self.state.pending_symbols())
            if action == ActionKind.CLOSE:
                self.assertNotIn(A, self.state.snapshot().positions)
                self.assertEqual(
                    self.state.snapshot().observations[A].reopen_pending_date,
                    "2026-12-30",
                )
            else:
                pos = self.state.snapshot().positions[A]
                self.assertEqual(pos.dca_count, int(action == ActionKind.ADD))
            self.assertEqual(self.rows("trades")[-1]["quantity"], quantity)
        self.state.save()
        self.start("AUTOA")
        await self.flush()
        self.assertEqual(
            [r["action"] for r in self.rows("trades")], ["OPEN", "ADD", "CLOSE"]
        )
        self.assertEqual(len({r["position_id"] for r in self.rows("trades")}), 1)
        self.assertFalse(Path(self.state.journal.filename).exists())
