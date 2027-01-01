import asyncio
import datetime as dt
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from binance_common.errors import BadRequestError

from tests.fixtures.history import BN, NOW, A, HistoryCase, bars, held, stock_position
from trading.domain.market import AccountPositions, OIReading
from trading.domain.observation import Observation
from trading.domain.order import (
    ActionKind,
    ExecutionResult,
    ExecutionStatus,
    PreparedOrder,
    TradeIntent,
)
from trading.domain.position import OrderSide, PositionSide, StrategyTag, VolumeStop
from trading.domain.state import StatePatch
from trading.engine.scanner import ScanOutcome
from trading.markets.binance.data import BinanceMarketData
from trading.markets.binance.executor import BinanceExecutor
from trading.markets.binance.records import binance_bars
from trading.strategy.autobn.strategy import AUTOBN


class TradeHistoryTests(HistoryCase):
    async def test_rebuild_after_confirmed_close_before_workbook_or_history_flush(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "84.5",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertFalse(self.rows("trades"))
        legacy = self.root / "close_records.xlsx"
        legacy.write_bytes(b"prior workbook stays as is")
        combined = self.root / "logs" / "close_records.xlsx"
        combined.parent.mkdir(exist_ok=True)
        combined.write_bytes(b"previous combined report")
        for _ in range(2):
            self.start()
            await self.flush()
            [row] = self.report_rows()
            [event] = self.rows("trades")
            self.assertEqual(row["订单编号"], event["execution_id"])
            self.assertEqual((row["平仓价格"], row["平仓盈亏(USDT/CNY)"]), (85, -30))
            self.assertEqual(event["fill_price"], 84.5)
        self.assertEqual(legacy.read_bytes(), b"prior workbook stays as is")
        self.assertEqual(combined.read_bytes(), b"previous combined report")
        self.gateway.submit.assert_awaited_once()

    async def test_real_quantity_precision_reports_the_increment_not_the_decimal_mask(
        self,
    ):
        self.gateway.call = AsyncMock(
            side_effect=[
                {
                    "symbols": [
                        {
                            "symbol": BN,
                            "quoteAsset": "USDT",
                            "status": "TRADING",
                            "quantityPrecision": 3,
                            "quotePrecision": 6,
                        }
                    ]
                },
                {"markPrice": "100"},
                {"leverage": 5},
            ]
        )
        self.gateway.position_snapshot = AsyncMock(return_value=AccountPositions(()))
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 1234.56, "equity": 1234.56, "maintenance": 1}
        )
        data = BinanceMarketData(self.gateway, Mock())
        await data.refresh(NOW)
        executor = BinanceExecutor(self.gateway, data, Mock())
        order = await executor.prepare(TradeIntent(ActionKind.OPEN, BN, held(), 100))
        self.assertEqual(order.quantity, 1.234)
        self.assertEqual(order.quantity_step, 0.001)

    async def test_held_only_same_price_and_missing_oi(self):
        self.assertEqual(await self.process("OTHER"), ScanOutcome.PROCESSED)
        self.seed(held(tp_count=1))
        for minute in range(4):
            if minute == 2:
                self.data.oi_5m.side_effect = TimeoutError()
            if minute == 3:
                self.data.oi_5m.side_effect = None
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                ScanOutcome.PROCESSED,
            )
        await self.flush()
        rows = self.rows("market")
        self.assertEqual([r["symbol"] for r in rows], [BN] * 4)
        self.assertEqual(len({r["signal_time"] for r in rows}), 4)
        self.assertEqual([r["price"] for r in rows], [100] * 4)
        self.assertEqual(rows[0]["oi_5m"], {"value": 200, "time_ms": 1798608000000})
        self.assertEqual(rows[0]["oi_1h_peak"]["value"], 150)
        self.assertNotIn("oi_1h_peak", rows[1])
        self.assertNotIn("oi_5m", rows[1])
        self.assertEqual(rows[2]["oi_5m"], "unavailable")
        self.assertEqual(rows[3]["oi_5m"], rows[0]["oi_5m"])
        self.assertLess(rows[1]["take_profit"], rows[0]["take_profit"])
        self.assertFalse(self.rows("trades"))
        self.assertEqual(self.data.oi_5m.await_count, 4)
        self.assertEqual(self.data.oi_history.await_count, 4)

    async def test_simulated_open_add_close_and_reload(self):
        self.start("AUTOA")
        obs = Observation(
            name="测试",
            strategy=(StrategyTag.BZ,),
            price=90,
            timestamp=NOW.timestamp() - 86400,
            side=OrderSide.BUY,
        )
        self.state.apply(StatePatch(observations=((A, obs),)))
        self.data.fetch_bars.return_value = replace(
            bars(110, 1000),
            opens=(75,) * 29 + (90,),
            highs=(85,) * 29 + (120,),
            lows=(70,) * 29 + (80,),
            closes=(80,) * 29 + (110,),
            volumes=tuple(range(1, 30)) + (1000,),
        )
        self.assertEqual(await self.process(A), ScanOutcome.PROCESSED)
        await self.flush()
        self.assertFalse(self.rows("market"))
        self.assertEqual(self.rows("trades")[0]["action"], "OPEN")
        self.state.save()
        self.start("AUTOA")
        tomorrow = NOW + dt.timedelta(days=1)
        for now, price in [(tomorrow, 99), (tomorrow + dt.timedelta(days=4), 89)]:
            self.data.fetch_bars.return_value = replace(bars(price), volumes=(50,) * 30)
            await self.process(A, now)
        await self.flush()
        events = self.rows("trades")
        self.assertEqual([r["action"] for r in events], ["OPEN", "ADD", "CLOSE"])
        self.assertEqual([r["quantity"] for r in events], [100, 100, 200])
        self.assertEqual([r["fill_price"] for r in events], [110, 99, 89])
        self.assertEqual(events[1]["entry_price"], 104.5)
        self.assertEqual(events[1]["dca_count"], 1)
        self.assertEqual(events[2]["close_status"], "full")
        self.assertEqual(events[2]["atr"], 10)
        self.assertEqual(events[2]["previous_volume"], 50)
        self.assertTrue(all(r["simulated"] and r["mark_price"] is None for r in events))
        self.assertEqual(len({r["execution_id"] for r in events}), 3)
        self.assertEqual(
            len({r["position_id"] for r in events + self.rows("market")}), 1
        )
        [report] = self.report_rows()
        self.assertEqual(report["订单编号"], events[-1]["execution_id"])
        self.assertEqual(report["交易品种"], f"测试 {A}")
        self.assertEqual(report["平仓盈亏(USDT/CNY)"], -3100)
        first, last = self.rows("market")
        self.assertEqual(first["intent"], "ADD")
        self.assertEqual(last["intent"], "CLOSE")
        self.assertEqual(first["volume_threshold"], 18)
        self.assertEqual(first["previous_volume"], 50)
        self.assertEqual((first["high"] + first["low"]) / 2, 100)
        self.assertEqual(
            (first["entry_price"], first["take_profit"], first["stop_loss"]),
            (110, 130, 90),
        )
        self.assertEqual(last["entry_price"], 104.5)

    async def test_real_pending_signal_survives_restart_and_replay(self):
        self.data.fetch_bars.return_value = bars(101, 1000)
        self.data.oi_history.return_value = [
            {
                "timestamp": 1798500000000 + i * 3600000,
                "sumOpenInterest": 99 + 2 * (i % 2),
            }
            for i in range(30)
        ]
        self.data.lsr_1h = AsyncMock(
            return_value=[
                {"timestamp": 1798500000000 + 23 * 3600000, "longAccount": 0.5}
            ]
        )
        self.data.lsr_5m = AsyncMock(
            return_value=[{"longShortRatio": 0.5, "longAccount": 0.3}]
        )
        self.data.basis_rate = AsyncMock(return_value=0)
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "101.5"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {"status": "NEW"}
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        order = self.state.pending_order(BN)
        await self.flush()
        self.assertFalse(self.rows("trades") or self.rows("market"))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1.25",
            "avgPrice": "101.8",
            "orderId": 123,
            "updateTime": 1798608000200,
        }
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(days=2)), ScanOutcome.PROCESSED
        )
        self.data.fetch_bars.assert_not_awaited()
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(self.gateway.query_order.await_count, 2)
        self.assertFalse(self.rows("market"))
        self.assertFalse(self.rows("trades"))
        self.start()
        await self.flush()
        self.assertEqual(len(self.rows("trades")), 1)
        self.start()
        await self.flush()
        self.state.save()
        self.assertFalse(Path(self.state.journal.filename).exists())
        self.assertNotIn("UNWRITTEN_TRADES", json.loads(self.path.read_bytes()))
        [event] = self.rows("trades")
        self.assertEqual(
            event["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertEqual(event["execution_id"], order.client_order_id)
        self.assertEqual(dt.datetime.fromisoformat(event["signal_time"]), NOW)
        self.assertEqual(
            (event["signal_price"], event["mark_price"], event["fill_price"]),
            (101, 101.5, 101.8),
        )
        self.assertEqual((event["quantity"], event["exchange_order_id"]), (1.25, 123))
        self.assertEqual(
            (event["hl2"], event["atr"], event["stop_atr_sign"]), (100, 10, -1)
        )
        self.assertEqual(event["oi_5m"]["value"], 200)
        self.assertGreater(event["oi_threshold"], 100)
        self.assertTrue(event["strategy_version"])
        self.assertNotIn("account_equity", event)

    async def test_profit_cancel_during_check_and_absent_price(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(110)
        self.gateway.position_amount.side_effect = [(10, 100), asyncio.CancelledError()]
        self.gateway.submit.return_value = {
            "status": "CANCELED",
            "executedQty": "3",
            "price": "500",
        }
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual((event["quantity"], event["tp_count"]), (3, 1))
        self.assertIsNone(event["fill_price"])
        self.assertIsNone(event["mark_price"])
        self.assertEqual(event["close_status"], "unknown")
        self.assertEqual(event["stop_loss"], 105)
        self.assertEqual(event["before"]["stop_loss"], 90)
        self.assertEqual(self.report_rows()[0]["平仓价格"], 110)
        self.gateway.submit.assert_awaited_once()

    async def test_trade_log_unwritable_does_not_change_orders_and_retries(self):
        self.seed(held())
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "cumQuote": "84.5",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        directory = self.root / "logs" / "autobn"
        directory.mkdir(parents=True, exist_ok=True)
        blocker = directory / "trades"
        blocker.write_text("preserve")
        with self.assertLogs(level="ERROR"):
            await self.flush()
        self.assertEqual(blocker.read_text(), "preserve")
        self.assertIsNone(self.state.pending_order(BN))
        self.assertFalse(self.state.snapshot().positions)
        self.state.save()
        blocker.unlink()
        self.start()
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual(event["fill_price"], 84.5)
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_short_confirmation_keeps_source_time_and_does_not_refetch(self):
        data = BinanceMarketData(self.gateway, Mock())
        data.oi_history = AsyncMock(return_value=[{"sumOpenInterest": 100}] * 30)
        data.oi_5m = AsyncMock(
            return_value=[{"timestamp": 1798608000, "sumOpenInterest": 80}]
        )
        confirmation = await AUTOBN(data).check_side(BN, "SHORT", NOW)
        self.assertEqual(confirmation.oi, OIReading(80, 1798608000000))
        data.oi_history.assert_awaited_once_with(BN, NOW, "1d")
        data.oi_5m.assert_awaited_once_with(BN)

    async def test_reversal_records_two_fills_but_just_one_held_check(self):
        original = held()
        obs = Observation(
            name=BN,
            strategy=(StrategyTag.BD,),
            price=102,
            timestamp=NOW.timestamp() - 100,
            side=OrderSide.SELL,
        )
        self.state.apply(
            StatePatch(positions=((BN, original),), observations=((BN, obs),))
        )
        self.data.fetch_bars.return_value = replace(bars(99), quote_ms=1798611234123)
        self.data.bd_oi_windows = AsyncMock(
            return_value=(OIReading(80, 1798608000000), (100,))
        )
        self.data.basis_rate = AsyncMock(return_value=0.0)
        self.gateway.position_amount.side_effect = [(3, 100), (0, 0)]
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "98.75"}, {"leverage": 5}]
        )
        self.gateway.submit.side_effect = [
            {
                "status": "FILLED",
                "executedQty": "3",
                "avgPrice": "99.1",
                "orderId": 123,
            },
            {
                "status": "FILLED",
                "executedQty": "10",
                "avgPrice": "98.9",
                "orderId": 124,
            },
        ]
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        closing, opening = self.rows("trades")
        [row] = self.rows("market")
        self.assertEqual(row["position_id"], original.position_id)
        self.assertEqual(closing["position_id"], original.position_id)
        self.assertNotEqual(opening["position_id"], original.position_id)
        self.assertEqual(
            opening["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertEqual((closing["action"], opening["action"]), ("CLOSE", "OPEN"))
        self.assertEqual(
            (closing["close_status"], opening["mark_price"]), ("full", 98.75)
        )
        self.assertEqual(opening["oi_5m"]["value"], 80)
        self.assertEqual(row["quote_ms"], 1798611234123)
        self.assertEqual(self.gateway.submit.await_count, 2)
        self.data.oi_5m.assert_not_awaited()

    async def test_held_scan_vs_same_day_insufficient_history_and_pending(self):
        self.start("AUTOA")
        self.seed(stock_position(date=20261230, guard=VolumeStop(volume=1)), A)
        await self.process(A)
        tomorrow = NOW + dt.timedelta(days=1)
        self.data.fetch_bars.return_value = binance_bars([(0, 100, 105, 95, 100, 5)])
        await self.process(A, tomorrow)
        self.data.fetch_bars.return_value = bars()
        await self.process(A, tomorrow + dt.timedelta(minutes=1), exit_only=True)
        await self.flush()
        [row] = self.rows("market")
        self.assertTrue(row["exit_only"])
        self.assertFalse(self.rows("trades"))

    async def test_close_status_uses_actual_remaining_not_planned_ratio(self):
        self.data.fetch_bars.return_value = bars(110)
        self.gateway.position_amount.side_effect = [
            (10, 100),
            (0, 0),
            (0.1, 100),
            (0.04, 100),
        ]
        self.gateway.submit.side_effect = [
            {"status": "FILLED", "executedQty": "7", "avgPrice": "109.75"},
            {"status": "EXPIRED", "executedQty": "0.06", "avgPrice": "110.25"},
        ]
        for minute in range(2):
            self.seed(held())
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                ScanOutcome.PROCESSED,
            )
        await self.flush()
        events = self.rows("trades")
        self.assertEqual([e["close_status"] for e in events], ["full", "partial"])
        self.assertEqual([e["quantity"] for e in events], [7, 0.06])
        self.assertEqual([e["quantity_step"] for e in events], [0.001, 0.001])
        self.assertEqual(self.data.precision.call_count, 2)
        self.assertEqual([e["tp_count"] for e in events], [1, 1])
        self.assertEqual([e["fill_price"] for e in events], [109.75, 110.25])
        self.assertEqual(
            [r["平仓比例"] for r in self.report_rows()],
            ["70.00%", "100.00%"],
        )
        self.assertEqual(self.gateway.position_amount.await_count, 4)
        self.data.oi_5m.assert_not_awaited()

    async def test_live_add_records_post_check_average_not_fill_or_signal(self):
        self.seed(held(entry_price=115))
        self.gateway.positions = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": "115"}]
        )
        self.gateway.account = AsyncMock(
            return_value={"available": 10000, "equity": 10000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=[{"markPrice": "100.2"}, {"leverage": 5}]
        )
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "99.8",
        }
        self.gateway.position_amount.return_value = (4, 107.4)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["action"], "ADD")
        self.assertEqual(
            (
                trade["signal_price"],
                trade["mark_price"],
                trade["fill_price"],
                trade["entry_price"],
            ),
            (100, 100.2, 99.8, 107.4),
        )
        self.assertEqual(trade["take_profit"], 112.4)
        self.assertEqual(trade["dca_count"], 1)
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 107.4)
        self.gateway.position_amount.assert_awaited_once()
        self.assertFalse(self.report_rows())

    async def test_recovered_account_is_not_a_fake_open(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "SHORT", "entryPrice": "105"}]
        )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIn(BN, self.state.snapshot().positions)
        await self.flush()
        self.assertFalse(self.rows("trades") or self.rows("market"))
        self.gateway.submit.assert_not_awaited()

    async def test_order_fill_does_not_fabricate_quantity_or_average(self):
        self.seed(held())
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "origQty": "1",
            "price": "85",
            "cumQuote": "85",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertIsNone(trade["quantity"])
        self.assertIsNone(trade["fill_price"])
        self.assertEqual(trade["strategy_quantity"], 1)
        self.assertEqual(self.report_rows()[0]["平仓数量"], 1)

    async def test_non_fills_do_not_create_trades_or_pending_market_samples(self):
        original = held()
        self.seed(original)
        order = PreparedOrder(
            TradeIntent(ActionKind.CLOSE, BN, original, 90),
            1,
            90,
            100,
            client_order_id="at-test",
        )
        for status in (
            ExecutionStatus.UNKNOWN,
            ExecutionStatus.FAILED,
            ExecutionStatus.ABSENT,
            ExecutionStatus.NO_POSITION,
        ):
            self.state.remember_order(order, durable=True)
            self.engine.executor.reconcile = AsyncMock(
                return_value=ExecutionResult(status)
            )
            await self.process()
            self.assertEqual(
                self.state.pending_order(BN) is not None,
                status == ExecutionStatus.UNKNOWN,
            )
        await self.flush()
        self.data.fetch_bars.assert_not_awaited()
        self.assertFalse(self.rows("market") or self.rows("trades"))
        self.gateway.submit.assert_not_awaited()
        self.assertFalse(self.report_rows())

    async def test_cycle_flushes_when_no_intent_and_price_stop_does_not_request_oi(
        self,
    ):
        self.seed(held(tp_count=1))
        self.data.bootstrap = AsyncMock()
        self.data.universe.return_value = ()
        self.data.positions_snapshot.return_value = None
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        await self.engine.run_market_cycle(NOW)
        self.assertEqual(len(self.rows("market")), 1)
        self.data.oi_5m.reset_mock()
        self.data.oi_history.reset_mock()
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "2",
            "avgPrice": "not-a-number",
        }
        self.data.fetch_bars.return_value = bars(89)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual(len(self.rows("market")), 2)
        [closing] = self.rows("trades")
        self.assertIsNone(closing["fill_price"])
        self.assertEqual(closing["close_status"], "full")
        self.data.oi_5m.assert_not_awaited()
        self.data.oi_history.assert_not_awaited()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_missing_threshold_distinguishes_recovery_from_missing_reading(self):
        self.seed(held(guard=None))
        self.data.oi_history.side_effect = TimeoutError()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.data.oi_history.side_effect = None
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            ScanOutcome.PROCESSED,
        )
        await self.flush()
        first, second = self.rows("market")
        self.assertEqual(first["oi_5m"], {"value": 200, "time_ms": 1798608000000})
        self.assertEqual(first["recovered_oi_threshold"], "unavailable")
        self.assertEqual(second["recovered_oi_threshold"], 150)
        self.assertEqual(self.state.snapshot().positions[BN].guard.open_interest, 150)
        self.assertEqual(self.data.oi_5m.await_count, 2)
        self.assertEqual(self.data.oi_history.await_count, 2)

    async def test_bad_optional_exchange_field_does_not_drop_the_fill(self):
        self.seed(held())
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
            "orderId": object(),
            "updateTime": False,
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual(event["fill_price"], 84.5)
        self.assertIsNone(event["exchange_order_id"])
        self.assertIsNone(event["exchange_update_ms"])
        self.gateway.submit.assert_awaited_once()

    async def test_invalid_pending_signal_metadata_never_fabricates_or_masks_a_fill(
        self,
    ):
        original = held()
        self.seed(original)
        order = PreparedOrder(
            TradeIntent(ActionKind.CLOSE, BN, original, 89),
            3,
            89,
            100,
            client_order_id="at-abc",
        )
        self.state.remember_order(order)
        state = self.state.serialize()
        state["PENDING_ORDERS"][BN]["signal"] = "bad"
        self.path.write_text(json.dumps(state))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "3",
            "avgPrice": "88.8",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [fill] = self.rows("trades")
        self.assertIsNone(fill["signal_time"])
        self.assertIsNone(fill["strategy_version"])
        self.assertEqual(fill["execution_id"], "at-abc")
        self.assertEqual(fill["fill_price"], 88.8)
        self.data.fetch_bars.assert_not_awaited()
        self.gateway.submit.assert_not_awaited()

    async def test_retry_after_resolved_failure_does_not_submit_again(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        self.gateway.query_order.return_value = self.gateway.submit.return_value
        original = self.state._append_order_event

        def append(event):
            if event["type"] == "resolved":
                raise OSError("offline")
            original(event)

        with patch.object(self.state, "_append_order_event", side_effect=append):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
        self.assertIsNotNone(self.state.pending_order(BN))
        self.start()
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(minutes=1)),
            ScanOutcome.PROCESSED,
        )
        await self.flush()
        [event] = self.rows("trades")
        self.assertEqual(event["fill_price"], 84.5)
        self.gateway.submit.assert_awaited_once()
        self.gateway.query_order.assert_awaited_once()
        self.assertIsNone(self.state.pending_order(BN))

    async def test_known_fill_survives_failed_resolution_and_later_absence(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        original = self.state._append_order_event

        def fail_resolution(event):
            if event["type"] == "resolved":
                raise OSError("disk")
            original(event)

        with patch.object(
            self.state, "_append_order_event", side_effect=fail_resolution
        ):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
        pending = self.state.pending_order(BN)
        self.assertIsNotNone(pending)
        self.state.save()
        self.start()
        self.gateway.query_order.side_effect = BadRequestError("missing", -2013)
        self.gateway.confirm_no_exposure = AsyncMock(return_value=True)
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIsNone(self.state.pending_order(BN))
        self.start()
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["execution_id"], pending.client_order_id)
        self.assertEqual((trade["fill_price"], trade["close_status"]), (84.5, "full"))
        self.gateway.confirm_no_exposure.assert_awaited_once_with(BN)
        self.gateway.submit.assert_awaited_once()
        self.assertEqual(len(self.report_rows()), 1)

    async def test_unserializable_quote_time_cannot_prevent_submission(self):
        self.seed(held())
        self.data.fetch_bars.return_value = replace(bars(85), quote_ms=object())
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.gateway.submit.assert_awaited_once()
        await self.flush()
        self.assertIsNone(self.rows("trades")[0]["quote_ms"])
        self.assertIsNone(self.rows("market")[0]["quote_ms"])

    async def test_conflict_is_visible_even_when_exit_precedes_add_check(self):
        self.seed(
            held(
                position_side=PositionSide.SHORT,
                strategy=(StrategyTag.BD,),
                take_profit=70,
                stop_loss=115,
                stop_atr_sign=1,
                guard=None,
            )
        )
        self.data.recovery_symbols.return_value = (BN,)
        self.data.fetch_bars.return_value = bars(94)
        self.gateway.position_amount.side_effect = [(10, 100), (3, 100)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [check] = self.rows("market")
        [trade] = self.rows("trades")
        self.assertEqual(trade["take_profit_stage"], "first")
        self.assertTrue(check["exit_only"])
        self.assertTrue(trade["exit_only"])

    async def test_failed_reverse_long_keeps_partial_inputs_without_extra_queries(self):
        self.seed(
            held(
                position_side=PositionSide.SHORT,
                strategy=(StrategyTag.BD,),
                take_profit=75,
                stop_loss=115,
                stop_atr_sign=1,
                guard=None,
            )
        )
        self.long_observation()
        self.data.fetch_bars.return_value = bars(101, 15)
        stamp = 1798608000000
        self.data.oi_5m.return_value = [{"sumOpenInterest": "100", "timestamp": stamp}]
        self.data.oi_history.side_effect = [
            [{"sumOpenInterest": "150", "timestamp": stamp}] * 30,
            TimeoutError(),
        ]
        for minute in range(2):
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                ScanOutcome.PROCESSED,
            )
        self.data.fetch_bars.return_value = bars(100, 15)
        await self.process(now=NOW + dt.timedelta(minutes=2))
        await self.flush()
        first, second, third = self.rows("market")
        self.assertIs(first["reversal"], False)
        self.assertEqual(first["reversal_oi_5m"], {"value": 100, "time_ms": stamp})
        self.assertEqual(first["reversal_oi_1h_peak"], {"value": 150, "time_ms": stamp})
        self.assertEqual(second["reversal"], "unavailable")
        self.assertEqual(second["reversal_oi_1h_peak"], "unavailable")
        self.assertEqual((first | second)["reversal_oi_5m"]["value"], 100)
        self.assertIsNone(third["reversal_oi_5m"])
        self.assertIsNone(third["reversal_oi_1h_peak"])
        self.assertEqual(self.data.oi_5m.await_count, 2)
        self.assertEqual(self.data.oi_history.await_count, 2)
        self.gateway.submit.assert_not_awaited()

    async def test_reverse_short_does_not_overwrite_strict_management_oi(self):
        self.seed(held())
        obs = self.long_observation().model_copy(
            update={"side": OrderSide.SELL, "strategy": (StrategyTag.BD,)}
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        self.data.fetch_bars.return_value = bars(99)
        self.data.bd_oi_windows = AsyncMock(return_value=(OIReading(95), (100,)))
        self.data.oi_5m.return_value = [{"sumOpenInterest": 80}]
        self.gateway.position_amount.side_effect = [(2, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "2"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [check] = self.rows("market")
        [fill] = self.rows("trades")
        for row in (check, fill):
            self.assertIs(row["reversal"], False)
            self.assertEqual(row["reversal_oi_5m"]["value"], 95)
            self.assertEqual(row["oi_5m"]["value"], 80)
        self.assertEqual(fill["close_reason"], "OI止损")
        self.data.oi_5m.assert_awaited_once_with(BN, require_current=True)
        self.data.bd_oi_windows.assert_awaited_once_with(BN, NOW)
        self.gateway.submit.assert_awaited_once()

    async def test_reversal_confirmation_error_is_not_a_negative_signal(self):
        self.seed(held())
        obs = Observation(
            name=BN,
            strategy=(StrategyTag.BD,),
            price=102,
            timestamp=NOW.timestamp() - 10,
            side=OrderSide.SELL,
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        self.data.fetch_bars.return_value = bars(99)
        self.data.bd_oi_windows = AsyncMock(
            side_effect=[TimeoutError(), (None, None), (OIReading(95), (100,))]
        )
        for minute in range(3):
            self.assertEqual(
                await self.process(now=NOW + dt.timedelta(minutes=minute)),
                ScanOutcome.PROCESSED,
            )
        await self.flush()
        first, second, third = self.rows("market")
        self.assertEqual(first["reversal"], "unavailable")
        self.assertNotIn("reversal", second)
        self.assertIs(third["reversal"], False)
        self.assertEqual(self.data.bd_oi_windows.await_count, 3)
        self.assertEqual(self.data.oi_5m.await_count, 3)
        self.gateway.submit.assert_not_awaited()

    async def test_recovery_stop_check_survives_rejected_order(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": "105"}]
        )
        self.data.oi_history.return_value = [{"sumOpenInterest": 210}] * 30
        self.gateway.position_amount.return_value = (1, 105)
        self.gateway.submit.return_value = {"status": "REJECTED"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("market")
        self.assertEqual(
            (row["intent"], row["oi_5m"]["value"], row["recovered_oi_threshold"]),
            ("CLOSE", 200, 210),
        )
        self.assertEqual(
            row["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertFalse(self.rows("trades"))
        self.data.oi_5m.assert_awaited_once_with(BN, require_current=False)
        self.data.oi_history.assert_awaited_once_with(BN, NOW, "1h")
