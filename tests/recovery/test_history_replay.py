import datetime as dt
import json
from unittest.mock import patch

from tests.fixtures.history import BN, NOW, HistoryCase, bars, held
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.engine import engine
from trading.engine.scanner import ScanOutcome


class HistoryReplayTests(HistoryCase):
    async def test_invalid_unicode_in_version_keeps_confirmed_fill_and_signal_time(
        self,
    ):
        pos = held()
        self.seed(pos)
        self.state.remember_order(
            PreparedOrder(
                TradeIntent(ActionKind.CLOSE, BN, pos, 89),
                3,
                89,
                100,
                client_order_id="at-t",
            )
        )
        raw = self.state.serialize()
        raw["PENDING_ORDERS"][BN]["signal"] = {
            "signal_time": NOW.isoformat(),
            "strategy_version": "\ud800",
        }
        self.path.write_text(json.dumps(raw))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "3",
            "avgPrice": "88.8",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertIsNone(row["strategy_version"])
        self.assertEqual(row["signal_time"], NOW.isoformat())
        self.assertEqual((row["execution_id"], row["fill_price"]), ("at-t", 88.8))
        self.assertIsNone(self.state.pending_order(BN))
        self.gateway.submit.assert_not_awaited()

    async def test_confirmation_is_archived_even_if_resolution_stays_pending(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0), (0, 0)]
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

        with (
            patch.object(
                self.state, "_append_order_event", side_effect=fail_resolution
            ),
            patch.object(
                engine, "market_time", side_effect=lambda now=None: now or NOW
            ),
        ):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
        self.start()
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        await self.flush()
        [first] = self.rows("trades")
        self.assertEqual(first["confirmed_time"], NOW.isoformat())
        self.state.save()
        self.start()
        later = NOW + dt.timedelta(days=5)
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.6",
        }
        with patch.object(
            engine, "market_time", side_effect=lambda now=None: now or later
        ):
            self.assertEqual(await self.process(now=later), ScanOutcome.PROCESSED)
        await self.flush()
        self.start()
        await self.flush()
        self.assertEqual(self.rows("trades"), [first])
        self.assertEqual(first["fill_price"], 84.5)
        self.assertIsNone(self.state.pending_order(BN))
        self.gateway.submit.assert_awaited_once()

    async def test_broken_metadata_in_pending_never_leaks_into_archive(self):
        self.seed(held())
        order = PreparedOrder(
            TradeIntent(ActionKind.CLOSE, BN, held(), 89),
            3,
            89,
            100,
            client_order_id="at-t",
        )
        self.state.remember_order(order)
        raw = self.state.serialize()
        raw["PENDING_ORDERS"][BN]["signal"] = {
            "arbitrary": "not part of signal",
            "signal_time": "invalid",
            "strategy_version": {},
            "quote_ms": False,
            "position_id": "other",
        }
        self.path.write_text(json.dumps(raw))
        self.start()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "3",
            "avgPrice": "88.8",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("trades")
        self.assertNotIn("arbitrary", row)
        self.assertIsNone(row["signal_time"])
        self.assertIsNone(row["strategy_version"])
        self.assertIsNone(row["quote_ms"])
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertEqual(row["quantity"], 3)

    async def test_lost_journal_and_cross_month_recheck_do_not_duplicate_fill(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0), (0, 0)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "84.5",
        }
        append = self.state._append_order_event

        def fail_after_submit(event):
            if self.gateway.submit.await_count:
                raise OSError("order recovery file temporarily unavailable")
            append(event)

        with (
            patch.object(engine, "market_time", side_effect=lambda x=None: x or NOW),
            patch.object(
                self.state, "_append_order_event", side_effect=fail_after_submit
            ),
            self.assertLogs(level="ERROR"),
        ):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
        self.assertIsNotNone(self.state.pending_order(BN))
        await self.flush()
        [original] = self.rows("trades")
        self.start()
        self.gateway.query_order.return_value = self.gateway.submit.return_value
        later = NOW + dt.timedelta(days=40)
        with patch.object(engine, "market_time", side_effect=lambda x=None: x or later):
            self.assertEqual(await self.process(now=later), ScanOutcome.PROCESSED)
        await self.flush()
        self.start()
        await self.flush()
        self.gateway.submit.assert_awaited_once()
        self.gateway.query_order.assert_awaited_once()
        self.assertIsNone(self.state.pending_order(BN))
        self.assertEqual(self.rows("trades"), [original])
        [row] = self.report_rows()
        self.assertEqual(row["订单编号"], original["execution_id"])
        self.assertTrue((self.root / "logs/close_records_2026.xlsx").is_file())
        self.assertFalse((self.root / "logs/close_records_2027.xlsx").exists())

    async def test_first_confirmation_after_month_end_uses_confirmation_month(self):
        self.seed(held())
        self.state.save()
        self.data.fetch_bars.return_value = bars(85)
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "NEW"}
        self.gateway.query_order.side_effect = [
            {"status": "NEW"},
            {"status": "FILLED", "executedQty": "1", "avgPrice": "84.5"},
        ]
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        self.start()
        later = NOW + dt.timedelta(days=40)
        with patch.object(engine, "market_time", side_effect=lambda x=None: x or later):
            self.assertEqual(await self.process(now=later), ScanOutcome.PROCESSED)
        await self.flush()
        self.start()
        await self.flush()
        [original] = self.rows("trades")
        self.assertEqual(original["confirmed_time"], later.isoformat())
        self.assertEqual(original["signal_time"], NOW.isoformat())
        self.assertTrue(
            (self.state.history.root / "trades" / "2027-02.jsonl").is_file()
        )
        [row] = self.report_rows()
        self.assertEqual(row["订单编号"], original["execution_id"])
        self.assertEqual(row["平仓时间"], later.strftime("%Y-%m-%d %H:%M:%S"))
        self.assertTrue((self.root / "logs/close_records_2027.xlsx").is_file())
        self.assertFalse((self.root / "logs/close_records_2026.xlsx").exists())
        self.gateway.submit.assert_awaited_once()
