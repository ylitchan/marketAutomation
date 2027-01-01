import datetime as dt
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from tests.fixtures.history import BN, NOW, A, HistoryCase, bars, held, stock_position
from trading.domain.observation import Observation
from trading.domain.order import (
    ActionKind,
    AshareIntent,
    ExecutionResult,
    ExecutionStatus,
)
from trading.domain.position import AshareInventory, OrderSide, StrategyTag, VolumeStop
from trading.domain.state import StatePatch
from trading.engine import engine
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext
from trading.notifications.ashare import build_daily_report
from trading.state.state import TradingState

TOMORROW = NOW + dt.timedelta(days=1)


class AshareT1Tests(HistoryCase):
    def setUp(self):
        super().setUp()
        self.start("AUTOA")
        self.stock = stock_position(
            name="测试",
            strategy=(StrategyTag.BZ, StrategyTag.N),
            guard=VolumeStop(volume=1),
            stop_loss=60,
        )
        self.obs = Observation(
            name="测试",
            price=60,
            timestamp=NOW.timestamp() - 86400,
            side=OrderSide.BUY,
            strategy=self.stock.strategy,
        )

    def seed_stock(self, **changes):
        if "date" in changes:
            changes.setdefault("inventory", AshareInventory.initial(changes["date"]))
        self.seed(self.stock.model_copy(update=changes), A)
        obs = self.obs.model_copy(
            update={"strategy": changes.get("strategy", self.obs.strategy)}
        )
        self.state.apply(StatePatch(observations=((A, obs),)))
        self.state.save()

    async def execute(self, kind, price, now=NOW):
        context = MarketContext(now)
        day = context.trading_day
        if kind == ActionKind.OPEN:
            position = self.stock.model_copy(
                update={"date": day, "inventory": AshareInventory.initial(day)}
            )
        else:
            position = self.state.snapshot().positions[A]
        intent = AshareIntent(
            kind, A, position, price, 10, observation=self.obs, trading_day=day
        )
        return await self.engine.execute_action(intent, context)

    async def scan(self, price, now=NOW, *, exit_only=False):
        self.data.fetch_bars.return_value = bars(price)
        self.assertEqual(
            await self.process(A, now, exit_only=exit_only), ScanOutcome.PROCESSED
        )

    async def test_first_lot_and_direct_exit_use_shanghai_session_not_confirmation(
        self,
    ):
        session = NOW.replace(hour=0, minute=10).astimezone(dt.UTC)
        with patch.object(
            engine, "market_time", side_effect=lambda value=None: value or TOMORROW
        ):
            self.assertTrue(await self.execute(ActionKind.OPEN, 100, session))
        self.start("AUTOA")
        await self.scan(55)
        self.notifications.send.reset_mock()
        self.assertFalse(await self.execute(ActionKind.CLOSE, 55))
        self.notifications.send.assert_not_awaited()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(
            (trade["action"], trade["quantity"], trade["open_date"]),
            ("OPEN", 100, 20261230),
        )
        self.assertEqual(
            trade["inventory"],
            {"shares": 100, "last_buy_date": 20261230, "last_buy_shares": 100},
        )
        self.assertFalse(self.rows("market"))
        self.assertTrue(await self.execute(ActionKind.CLOSE, 55, TOMORROW))
        self.assertNotIn(A, self.state.snapshot().positions)

    async def test_sell_only_old_lots_then_wait_for_a_fresh_signal(self):
        self.seed_stock()
        await self.scan(88)
        await self.scan(76)
        self.start("AUTOA")
        before = self.state.snapshot().positions[A]
        self.assertEqual((before.dca_count, before.entry_price), (2, 88))
        await self.scan(55, exit_only=True)
        self.assertIn(A, self.state.snapshot().positions)
        partial = self.state.snapshot().positions[A]
        self.assertEqual(partial.position_id, self.stock.position_id)
        self.assertEqual(partial.entry_price, 88)
        self.assertEqual(partial.strategy, before.strategy)
        self.assertEqual(
            (partial.stop_atr_sign, partial.stop_loss, partial.take_profit),
            (-1, 60, before.take_profit),
        )
        self.assertEqual(self.state.snapshot().observations[A], self.obs)
        msg = self.notifications.send.await_args.args[0]
        self.assertIn("33.33%", msg.content)
        self.assertIn("初始止损", msg.content)
        self.assertIn("剩余股数：** 200", msg.content)
        self.assertIn("-3300.00 CNY", msg.content)
        self.start("AUTOA")
        self.assertEqual(self.state.snapshot().positions[A], partial)
        self.notifications.send.reset_mock()
        with patch.object(
            self.engine.executor, "submit", wraps=self.engine.executor.submit
        ) as submit:
            await self.scan(55)
            self.assertFalse(await self.execute(ActionKind.CLOSE, 55))
            submit.assert_not_awaited()
        self.notifications.send.assert_not_awaited()
        self.assertFalse(self.state.pending_symbols())
        self.assertEqual(self.state.snapshot().positions[A], partial)
        self.state.save()
        self.start("AUTOA")
        self.data.daily_bar = AsyncMock(return_value={"close": 90})
        report = await build_daily_report(self.data, NOW, self.state.snapshot())
        self.assertIn("策略持仓股数：** `200`", report.content)
        self.assertIn("18,000.00 CNY", report.content)
        self.assertIn("400.00 CNY", report.content)
        self.data.daily_bar.return_value = None
        unpriced = await build_daily_report(self.data, NOW, self.state.snapshot())
        self.assertIn("策略持仓股数：** `200`", unpriced.content)
        self.assertIn("暂不可估值", unpriced.content)
        await self.scan(88, TOMORROW)
        self.assertIn(A, self.state.snapshot().positions)
        self.notifications.send.assert_not_awaited()
        await self.scan(94, TOMORROW)
        self.assertNotIn(A, self.state.snapshot().positions)
        obs = self.state.snapshot().observations[A]
        self.assertEqual(obs.strategy, (StrategyTag.BZ,))
        self.assertEqual(obs.reopen_pending_date, "2026-12-31")
        await self.flush()
        events = self.rows("trades")
        self.assertEqual(
            [r["action"] for r in events], ["ADD", "ADD", "CLOSE", "CLOSE"]
        )
        first, last = events[-2:]
        self.assertEqual(
            first["before"]["inventory"],
            {"shares": 300, "last_buy_date": 20261230, "last_buy_shares": 200},
        )
        self.assertEqual(first["inventory"]["shares"], 200)
        self.assertEqual(
            (first["close_reason"], last["close_reason"]), ("初始止损", "止盈")
        )
        for row, qty, remaining, ratio, status in [
            (first, 100, 200, 1 / 3, "partial"),
            (last, 200, 0, 1, "full"),
        ]:
            self.assertEqual(
                {row[k] for k in ("quantity", "order_quantity", "strategy_quantity")},
                {qty},
            )
            self.assertEqual(
                (
                    row["remaining_quantity"],
                    row["order_close_ratio"],
                    row["close_status"],
                ),
                (remaining, ratio, status),
            )
        self.assertEqual(
            {row["position_id"] for row in events}, {self.stock.position_id}
        )
        self.assertEqual(
            [
                (r["平仓数量"], r["平仓比例"], r["平仓盈亏(USDT/CNY)"])
                for r in self.report_rows()
            ],
            [(100, "33.33%", -3300), (200, "100.00%", 1200)],
        )

    async def test_partial_profit_does_not_become_stop_reason_or_phantom_cost(self):
        self.seed_stock()
        await self.scan(88)
        await self.scan(100)
        self.start("AUTOA")
        self.assertIn(A, self.state.snapshot().positions)
        await self.scan(80)
        active = self.state.snapshot().positions[A]
        self.assertEqual(
            (active.entry_price, active.dca_count, active.take_profit), (87, 2, 89.5)
        )
        self.assertFalse(await self.execute(ActionKind.CLOSE, 54))
        await self.scan(54, TOMORROW)
        await self.flush()
        rows = self.rows("trades")
        self.assertEqual([t["quantity"] for t in rows], [100, 100, 100, 200])
        self.assertEqual(
            [t["close_reason"] for t in rows if t["action"] == "CLOSE"],
            ["止盈", "初始止损"],
        )
        self.assertEqual(rows[-1]["close_entry_price"], 87)

    async def test_missing_inventory_does_not_invent_shares_or_rewrite_snapshot(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        await self.execute(ActionKind.CLOSE, 55)
        await self.flush()
        self.state.save()
        row = json.loads(self.path.read_bytes())
        del row["POSITIONS"][A]["inventory"]
        invalid = json.dumps(row).encode()
        self.path.write_bytes(invalid)
        state = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(self.path.read_bytes(), invalid)

    async def test_binance_position_and_history_never_include_stock_inventory(self):
        self.start()
        self.seed(held())
        self.assertNotIn("inventory", self.state.serialize()["POSITIONS"][BN])
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "85",
        }
        self.data.fetch_bars.return_value = bars(85)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [trade] = self.rows("trades")
        [check] = self.rows("market")
        for row in (trade, trade["before"], check):
            self.assertNotIn("inventory", row)

    async def test_invalid_stock_snapshot_is_not_loadable_or_compacted(self):
        self.seed_stock()
        base = json.loads(self.path.read_bytes())
        row = base["POSITIONS"][A]
        lot = {"shares": 100, "last_buy_date": 20261229, "last_buy_shares": 100}
        for change in (
            {"shares": True},
            {"shares": 0},
            {"shares": 101},
            {"shares": 100.5},
            {"shares": "100"},
            {"last_buy_shares": -1},
            {"last_buy_shares": 0},
            {"last_buy_shares": 101},
            {"last_buy_date": 20261228},
            {"last_buy_date": 20261230},
            {"last_buy_date": 20260230},
            {"last_buy_date": "20261229"},
        ):
            with self.subTest(change=change):
                row["inventory"] = lot | change
                invalid = json.dumps(base).encode()
                self.path.write_bytes(invalid)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), invalid)

    async def test_stale_exit_cannot_resell_locked_shares_after_reload(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        decision = await self.engine.strategy.manage_position(
            A, bars(55), self.state.snapshot(), MarketContext(NOW)
        )
        intent = decision.intent
        self.assertTrue(await self.engine.execute_action(intent, MarketContext(NOW)))
        self.state.save()
        self.start("AUTOA")
        with patch.object(
            self.engine.executor, "submit", wraps=self.engine.executor.submit
        ) as submit:
            self.assertFalse(
                await self.engine.execute_action(intent, MarketContext(NOW))
            )
            self.assertFalse(
                await self.engine.execute_action(intent, MarketContext(TOMORROW))
            )
            submit.assert_not_called()
        await self.flush()
        self.assertEqual([r["quantity"] for r in self.rows("trades")], [100, 100])

    async def test_requested_exit_is_distinct_from_sellable_order(self):
        self.seed_stock()
        await self.scan(88)
        await self.scan(55)
        await self.flush()
        _, close = self.rows("trades")
        self.assertEqual(close["requested_close_ratio"], 1)
        self.assertEqual(close["order_close_ratio"], 0.5)
        self.assertEqual(close["remaining_quantity"], 100)

    async def test_close_cooldown_uses_the_same_session_as_the_unlock(self):
        self.seed_stock(date=20261230)
        shanghai_next_day = TOMORROW.replace(hour=0, minute=10).astimezone(dt.UTC)
        self.assertTrue(await self.execute(ActionKind.CLOSE, 80, shanghai_next_day))
        self.start("AUTOA")
        self.assertEqual(
            self.state.snapshot().observations[A].reopen_pending_date, "2026-12-31"
        )

    async def test_replay_checks_last_buy_and_quantity_even_if_snapshot_agrees(self):
        self.seed_stock(date=20261228)
        await self.execute(ActionKind.ADD, 96, NOW - dt.timedelta(days=1))
        await self.flush()
        self.state.save()
        saved = self.path.read_bytes()
        await self.execute(ActionKind.ADD, 88)
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        inventory = event["position"]["inventory"]
        for change in (
            {"shares": 200},
            {"last_buy_date": 20261229},
            {"last_buy_shares": 200},
        ):
            with self.subTest(change=change):
                wrong = inventory | change
                invalid = event | {
                    "trade": event["trade"] | {"inventory": wrong},
                    "position": event["position"] | {"inventory": wrong},
                }
                data = json.dumps(invalid).encode() + b"\n"
                journal.write_bytes(data)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), saved)
                self.assertEqual(journal.read_bytes(), data)
                self.assertFalse(state.history.unwritten)

    async def test_previous_inventory_must_match_saved_position_before_full_sale(self):
        self.seed_stock(date=20261228)
        await self.execute(ActionKind.ADD, 88)
        self.state.save()
        before = self.path.read_bytes()
        await self.execute(ActionKind.CLOSE, 75, TOMORROW)
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        event["trade"]["before"]["inventory"]["last_buy_date"] = 20261229
        bad = json.dumps(event).encode() + b"\n"
        journal.write_bytes(bad)
        state = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(journal.read_bytes(), bad)

    async def test_snapshot_rejects_bad_partial_sale_and_null_inventory(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        await self.execute(ActionKind.CLOSE, 55)
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        add, close = snapshot["UNWRITTEN_TRADES"]
        for change in (
            {"order_quantity": 200, "order_close_ratio": 1},
            {"remaining_quantity": 50},
            {"order_close_ratio": 1},
            {"requested_close_ratio": 0.5},
            {"inventory": close["inventory"] | {"last_buy_date": 20261229}},
            {"inventory": close["inventory"] | {"shares": 200}},
            {"inventory": None},
            {"signal_time": TOMORROW.isoformat()},
        ):
            with self.subTest(change=change):
                damaged = snapshot | {"UNWRITTEN_TRADES": [add, close | change]}
                self.path.write_bytes(json.dumps(damaged).encode())
                with self.assertRaises(ValueError):
                    TradingState("AUTOA", self.path).load()
        snapshot["POSITIONS"][A]["inventory"] = None
        self.path.write_bytes(json.dumps(snapshot).encode())
        with self.assertRaises(ValueError):
            TradingState("AUTOA", self.path).load()

    async def test_partial_execution_keeps_odd_lot_and_prices_actual_sale(self):
        self.seed_stock()
        partial = ExecutionResult(
            ExecutionStatus.FILLED,
            quantity=50.0,
            price=50,
            executed_quantity=50.0,
            fill_price=50,
            entry_price=100,
            ratio=0.5,
            original_quantity=100,
            remaining_quantity=50.0,
        )
        with patch.object(self.engine.executor, "submit", return_value=partial):
            await self.scan(50)
        self.start("AUTOA")
        await self.scan(50)
        await self.flush()
        self.assertEqual([r["quantity"] for r in self.rows("trades")], [50, 50])
        self.assertNotIn(A, self.state.snapshot().positions)
        self.assertCountEqual(
            [row["平仓比例"] for row in self.report_rows()], ["50.00%", "100.00%"]
        )

    async def test_missing_inventory_cannot_be_replayed_or_archived(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 90)
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        for row in (event["position"], event["trade"], event["trade"]["before"]):
            row.pop("inventory", None)
        invalid = json.dumps(event).encode() + b"\n"
        journal.write_bytes(invalid)
        state = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(journal.read_bytes(), invalid)
        self.assertFalse(state.history.unwritten)

    async def test_locked_lot_is_not_a_close_or_a_reason_to_add_through_a_stop(self):
        self.seed_stock()
        await self.scan(88)
        await self.scan(55)
        self.start("AUTOA")
        await self.scan(55)
        await self.flush()
        self.assertEqual([r["action"] for r in self.rows("trades")], ["ADD", "CLOSE"])
        [check] = self.rows("market")
        self.assertIsNone(check["intent"])
        self.assertEqual(check["inventory"]["shares"], 100)
        self.assertEqual(self.state.snapshot().positions[A].dca_count, 1)

    async def test_repeated_daily_buys_reset_the_locked_lot_not_the_accumulated_count(
        self,
    ):
        self.seed_stock()
        self.assertTrue(await self.execute(ActionKind.ADD, 90))
        self.assertTrue(await self.execute(ActionKind.ADD, 80, TOMORROW))
        self.assertTrue(await self.execute(ActionKind.CLOSE, 60, TOMORROW))
        self.start("AUTOA")
        self.assertFalse(await self.execute(ActionKind.CLOSE, 60, TOMORROW))
        self.assertTrue(
            await self.execute(ActionKind.ADD, 70, TOMORROW + dt.timedelta(days=4))
        )
        self.start("AUTOA")
        active = self.state.snapshot().positions[A]
        self.assertEqual((active.entry_price, active.dca_count), (80, 3))
        await self.flush()
        rows = self.rows("trades")
        self.assertEqual([r["quantity"] for r in rows], [100, 100, 200, 100])
        self.assertEqual(
            rows[-1]["inventory"],
            {"shares": 200, "last_buy_date": 20270104, "last_buy_shares": 100},
        )

    async def test_saved_inventory_cannot_contradict_an_unwritten_fill(self):
        self.seed_stock(date=20261228)
        await self.execute(ActionKind.ADD, 88)
        await self.execute(ActionKind.CLOSE, 55)
        self.state.save()
        original = json.loads(self.path.read_bytes())
        row = original["POSITIONS"][A]
        lot = row["inventory"]
        for change in ({"shares": 200}, {"last_buy_date": 20261229}):
            with self.subTest(change=change):
                row["inventory"] = lot | change
                invalid = json.dumps(original).encode()
                self.path.write_bytes(invalid)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), invalid)

    async def test_older_unwritten_trade_is_not_the_latest_inventory(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        await self.execute(ActionKind.CLOSE, 55)
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        snapshot["UNWRITTEN_TRADES"] = snapshot["UNWRITTEN_TRADES"][:1]
        self.path.write_bytes(json.dumps(snapshot).encode())
        self.start("AUTOA")
        self.assertFalse(await self.execute(ActionKind.CLOSE, 55))
        self.assertTrue(await self.execute(ActionKind.CLOSE, 55, TOMORROW))
        await self.flush()
        self.assertEqual(self.rows("trades")[-1]["quantity"], 100)

    async def test_snapshot_cannot_restore_a_position_with_a_confirmed_full_exit(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        active = self.state.serialize()["POSITIONS"]
        self.assertTrue(await self.execute(ActionKind.CLOSE, 55, TOMORROW))
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        snapshot["POSITIONS"] = active
        self.path.write_bytes(json.dumps(snapshot).encode())
        with self.assertRaises(ValueError):
            TradingState("AUTOA", self.path).load()

    async def test_bz_volume_exit_keeps_tightened_rail_on_locked_shares(self):
        self.seed_stock(strategy=(StrategyTag.BZ,), guard=VolumeStop(volume=10))
        self.assertTrue(await self.execute(ActionKind.ADD, 88))
        await self.scan(94)
        self.start("AUTOA")
        active = self.state.snapshot().positions[A]
        self.assertEqual((active.stop_atr_sign, active.stop_loss), (-1, 90))
        await self.scan(85, TOMORROW)
        await self.flush()
        _, first, last = self.rows("trades")
        self.assertEqual(
            (first["quantity"], first["close_reason"]), (100, "成交量止损")
        )
        self.assertEqual(
            (last["quantity"], last["close_reason"]), (100, "移动止损(轨道)")
        )
        self.notifications.send.assert_not_awaited()

    async def test_partial_exit_replay_cannot_clear_n_or_start_cooldown(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        self.state.save()
        saved = self.path.read_bytes()
        await self.execute(ActionKind.CLOSE, 55)
        journal = Path(self.state.journal.filename)
        event = json.loads(journal.read_bytes())
        obs = event["observation"]
        for change in (
            {"observation": None},
            {"observation": obs | {"strategy": ["BZ"]}},
            {"observation": obs | {"reopen_pending_date": "2026-12-30"}},
            {"observation": obs | {"earliest_open_timestamp": TOMORROW.timestamp()}},
            {"position": event["position"] | {"close_reason": "成交量止损"}},
            {"pending_holding": {"action": "CLOSE", "position": event["position"]}},
        ):
            with self.subTest(field=next(iter(change))):
                bad = json.dumps(event | change).encode() + b"\n"
                journal.write_bytes(bad)
                state = TradingState("AUTOA", self.path)
                with self.assertRaises(ValueError):
                    state.load()
                state.save()
                self.assertEqual(self.path.read_bytes(), saved)
                self.assertEqual(journal.read_bytes(), bad)

    async def test_partial_sale_accepts_maintained_observation_on_replay(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        self.state.save()
        before = self.state.snapshot().observations[A]
        updated = before.model_copy(update={"price": 52.5, "bz_reference_high": 95})
        self.state.apply(StatePatch(observations=((A, updated),)))
        await self.execute(ActionKind.CLOSE, 55)
        self.start("AUTOA")
        self.assertEqual(self.state.snapshot().observations[A], updated)
        self.assertEqual(self.state.snapshot().positions[A].inventory.shares, 100)

    def reject_snapshot(self, snapshot):
        invalid = json.dumps(snapshot).encode()
        self.path.write_bytes(invalid)
        state = TradingState("AUTOA", self.path)
        with self.assertRaises(ValueError):
            state.load()
        state.save()
        self.assertEqual(self.path.read_bytes(), invalid)

    async def test_first_add_day_cannot_unlock_a_lot_without_fill_evidence(self):
        self.seed_stock(entry_price=10, stop_loss=8.50, take_profit=14)
        await self.execute(ActionKind.ADD, 9.50)
        await self.execute(ActionKind.ADD, 9.10)
        await self.flush()
        self.state.save()
        data = json.loads(self.path.read_bytes())
        self.assertNotIn("UNWRITTEN_TRADES", data)
        self.start("AUTOA")
        self.assertTrue(await self.execute(ActionKind.CLOSE, 9.90))
        self.assertEqual(self.state.snapshot().positions[A].inventory.shares, 200)
        self.state.save()
        data["POSITIONS"][A]["inventory"]["last_buy_shares"] = 100
        self.reject_snapshot(data)

    async def test_n_and_fixed_protection_survive_partial_snapshot(self):
        self.seed_stock(stop_atr_sign=None)
        await self.execute(ActionKind.ADD, 88)
        await self.execute(ActionKind.CLOSE, 55)
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        for key, update in (
            ("POSITIONS", {"strategy": ["BZ", "DCA"]}),
            ("POSITIONS", {"stop_loss": 96}),
            ("POSITIONS", {"stop_atr_sign": 1}),
            ("OBSERVATIONS", {"strategy": ["BZ"]}),
            ("OBSERVATIONS", {"reopen_pending_date": "2026-12-30"}),
            ("OBSERVATIONS", {"earliest_open_timestamp": TOMORROW.timestamp()}),
        ):
            with self.subTest(key=key, update=update):
                self.reject_snapshot(snapshot | {key: {A: snapshot[key][A] | update}})
        self.reject_snapshot(snapshot | {"OBSERVATIONS": {}})

    async def test_partial_journal_cannot_change_n_stop_or_rail_even_in_both_rows(self):
        self.seed_stock(entry_price=10, stop_loss=8.5, stop_atr_sign=None)
        await self.execute(ActionKind.ADD, 9.5)
        self.state.save()
        await self.execute(ActionKind.CLOSE, 10)
        journal = Path(self.state.journal.filename)
        original = journal.read_bytes()
        for key, value in (("stop_loss", 9.8), ("stop_atr_sign", 1)):
            for change_before in (False, True):
                with self.subTest(key=key, change_before=change_before):
                    event = json.loads(original)
                    event["trade"][key] = value
                    event["position"][key] = value
                    if change_before:
                        event["trade"]["before"][key] = value
                    bad = json.dumps(event).encode() + b"\n"
                    journal.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        TradingState("AUTOA", self.path).load()
                    self.assertEqual(journal.read_bytes(), bad)
        journal.write_bytes(original)
        self.start("AUTOA")
        self.assertEqual(self.state.snapshot().positions[A].stop_loss, 8.5)

    async def test_duplicate_sale_with_new_id_must_not_reuse_same_inventory(self):
        self.seed_stock(entry_price=10, stop_loss=8.5, stop_atr_sign=None)
        await self.execute(ActionKind.ADD, 9.5)
        await self.execute(ActionKind.CLOSE, 10)
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        add, close = snapshot["UNWRITTEN_TRADES"]
        copied = close | {
            "execution_id": "another-sale",
            "signal_time": (NOW + dt.timedelta(minutes=1)).isoformat(),
        }
        for original in (
            [add, close, copied],
            [close, copied],
            [add, add | {"execution_id": "another-buy"}],
        ):
            with self.subTest(ids=[row["execution_id"] for row in original]):
                self.reject_snapshot(snapshot | {"UNWRITTEN_TRADES": original})

    async def test_unwritten_fills_may_skip_other_published_sales_and_buys(self):
        self.seed_stock()
        await self.execute(ActionKind.ADD, 88)
        await self.execute(ActionKind.CLOSE, 55)
        await self.execute(ActionKind.ADD, 80)
        await self.execute(ActionKind.ADD, 78, TOMORROW)
        await self.execute(ActionKind.CLOSE, 60, TOMORROW)
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        events = snapshot["UNWRITTEN_TRADES"]
        for indices in ((0, 2, 4), (1, 3), (0, 4), (1, 4), (0, 1, 2, 3, 4)):
            with self.subTest(indices=indices):
                data = snapshot | {"UNWRITTEN_TRADES": [events[i] for i in indices]}
                self.path.write_bytes(json.dumps(data).encode())
                self.start("AUTOA")
                held = self.state.snapshot().positions[A]
                self.assertEqual(
                    (held.inventory.shares, held.inventory.sellable(20261231)), (100, 0)
                )
                self.assertEqual(len(self.state.history.unwritten), len(indices))

    async def test_add_replay_also_checks_n_observation_and_fixed_volume(self):
        self.seed_stock(stop_atr_sign=None)
        await self.execute(ActionKind.ADD, 88)
        journal = Path(self.state.journal.filename)
        original = journal.read_bytes()
        for change in ("missing_n", "cooldown", "changed_volume"):
            with self.subTest(change=change):
                event = json.loads(original)
                if change == "missing_n":
                    event["observation"]["strategy"] = ["BZ"]
                elif change == "cooldown":
                    event["observation"]["reopen_pending_date"] = "2026-12-30"
                else:
                    event["position"]["stop_guard_threshold"] = 123
                    event["trade"]["volume_threshold"] = 123
                    event["trade"]["before"]["volume_threshold"] = 123
                bad = json.dumps(event).encode() + b"\n"
                journal.write_bytes(bad)
                with self.assertRaises(ValueError):
                    TradingState("AUTOA", self.path).load()
                self.assertEqual(journal.read_bytes(), bad)

    async def test_friday_to_monday_has_no_intermediate_purchase_day(self):
        monday = NOW.replace(day=28)
        self.seed_stock(date=20261225)
        await self.execute(ActionKind.ADD, 88, monday)
        await self.execute(ActionKind.ADD, 80, monday)
        await self.flush()
        self.state.save()
        self.start("AUTOA")
        self.assertEqual(
            self.state.snapshot().positions[A].inventory.sellable(20261228), 100
        )
        data = json.loads(self.path.read_bytes())
        data["POSITIONS"][A]["inventory"]["last_buy_shares"] = 100
        self.reject_snapshot(data)

    async def test_archived_partial_snapshot_requires_a_valid_stock_strategy(self):
        self.seed_stock(entry_price=10, stop_loss=8.5, stop_atr_sign=None)
        await self.execute(ActionKind.ADD, 9.5)
        await self.execute(ActionKind.CLOSE, 10)
        await self.flush()
        self.state.save()
        snapshot = json.loads(self.path.read_bytes())
        self.assertNotIn("UNWRITTEN_TRADES", snapshot)
        position = snapshot["POSITIONS"][A]
        self.assertEqual(position["strategy"], ["BZ", "N", "DCA"])
        for tags in (
            ["N", "DCA"],
            ["BZ", "DCA", "N"],
            ["BZ", "BZ", "N", "DCA"],
            ["BD", "N", "DCA"],
            ["BZ", "N", "DCA", "Basis"],
        ):
            with self.subTest(tags=tags):
                self.reject_snapshot(
                    snapshot | {"POSITIONS": {A: position | {"strategy": tags}}}
                )
        self.path.write_bytes(json.dumps(snapshot).encode())
        self.start("AUTOA")
        self.data.fetch_bars.return_value = bars(8.4)
        self.assertEqual(await self.process(A, TOMORROW), ScanOutcome.PROCESSED)
        await self.flush()
        self.assertNotIn(A, self.state.snapshot().positions)
        self.assertEqual(
            [row["quantity"] for row in self.rows("trades")], [100, 100, 100]
        )
        self.assertEqual(self.rows("trades")[-1]["close_reason"], "初始止损")

    async def test_snapshot_without_pending_history_rejects_unsettleable_cost(self):
        self.seed_stock()
        snapshot = json.loads(self.path.read_bytes())
        position = snapshot["POSITIONS"][A]
        for change in (
            {"entry_price": 0},
            {"entry_price": -1},
            {"entry_price": float("nan")},
            {"stop_loss": float("inf")},
            {"take_profit": float("nan")},
            {"strategy": ["N"]},
        ):
            with self.subTest(change=change):
                self.reject_snapshot(snapshot | {"POSITIONS": {A: position | change}})
