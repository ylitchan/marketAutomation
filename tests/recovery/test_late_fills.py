import asyncio
import datetime as dt
from unittest.mock import AsyncMock, Mock, patch

from tests.fixtures.history import BN, NOW, HistoryCase, held
from trading.domain.market import AccountPositions
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import StrategyTag
from trading.domain.state import StatePatch
from trading.engine.scanner import ScanOutcome
from trading.markets.binance.data import BinanceMarketData
from trading.strategy.autobn.observation import REOPEN_COOLDOWN_SECONDS


class LateFillsTests(HistoryCase):
    async def test_late_add_zero_remaining_records_fill_without_reviving_old_position(
        self,
    ):
        order = self.pending_fill(ActionKind.ADD)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (0, 0)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertEqual(
            (row["action"], row["dca_count"], row["remaining_quantity"]), ("ADD", 1, 0)
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.state.pending_symbols() or self.rows("market"))
        self.gateway.submit.assert_not_awaited()
        self.gateway.query_order.assert_awaited_once_with(BN, order.client_order_id)
        self.gateway.position_amount.assert_awaited_once_with(BN, "LONG")

    async def test_immediate_add_zero_remaining_does_not_create_close_or_extra_order(
        self,
    ):
        original = held(entry_price=115)
        self.seed(original)
        self.state.save()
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
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(
            (row["action"], row["dca_count"], row["remaining_quantity"]), ("ADD", 1, 0)
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.submit.assert_awaited_once()
        self.gateway.position_amount.assert_awaited_once()

    async def test_late_add_unknown_remaining_does_not_reverse_confirmed_flat(self):
        order = self.pending_fill(ActionKind.ADD)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.state.save()
        self.start()
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        self.assertNotIn(BN, self.state.snapshot().positions)
        [row] = self.rows("trades")
        self.assertIsNone(row["remaining_quantity"])
        self.assertEqual(row["execution_id"], order.client_order_id)
        self.assertEqual(row["dca_count"], 1)
        self.gateway.submit.assert_not_awaited()

    async def test_late_profit_cancel_cannot_undo_confirmed_flat(self):
        order = self.pending_fill(ActionKind.CLOSE, stage="first")
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.process()
        self.start()
        await self.flush()
        self.assertNotIn(BN, self.state.snapshot().positions)
        [row] = self.rows("trades")
        self.assertEqual(
            (row["execution_id"], row["close_status"], row["tp_count"]),
            (order.client_order_id, "unknown", 1),
        )
        self.gateway.submit.assert_not_awaited()

    async def test_late_add_with_new_exposure_requires_recovery_not_old_identity(self):
        order = self.pending_fill(ActionKind.ADD)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = (1, 101)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.require_position_recovery.assert_called_once_with(BN)
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "LONG", "entryPrice": 101}]
        )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertNotEqual(
            row["position_id"], self.state.snapshot().positions[BN].position_id
        )
        self.assertEqual(self.state.snapshot().positions[BN].strategy, (StrategyTag.N,))
        self.gateway.submit.assert_not_awaited()

    async def test_active_add_unknown_remaining_preserves_position_and_identity(self):
        order = self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        pos = self.state.snapshot().positions[BN]
        self.assertEqual(
            (pos.position_id, pos.dca_count), (order.intent.position.position_id, 1)
        )
        self.gateway.submit.assert_not_awaited()

    async def test_flat_journal_fault_isolated_from_pending_and_other_positions(self):
        order = self.pending_fill(ActionKind.ADD)
        self.seed(held(name="KEEP"), "KEEP")
        self.state.save()
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [
            AccountPositions(
                ({"symbol": "KEEP", "positionSide": "LONG", "entryPrice": 100},)
            ),
            None,
        ]
        self.data.universe.return_value = ()
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        self.gateway.query_order.assert_awaited_once_with(BN, order.client_order_id)
        self.assertEqual(self.data.fetch_bars.await_args.args[0], "KEEP")
        self.assertLess(self.state.snapshot().positions["KEEP"].take_profit, 125)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual(self.gateway.query_order.await_count, 2)
        self.assertEqual([x["symbol"] for x in self.rows("market")], ["KEEP", "KEEP"])
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.gateway.submit.assert_not_awaited()

    async def test_flat_journal_fault_does_not_manage_stale_position_again(self):
        self.seed(held())
        self.state.save()
        self.data.bootstrap = AsyncMock()
        self.data.positions_snapshot.side_effect = [AccountPositions(()), None]
        self.data.universe.return_value = ()
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()
        with (
            patch.object(
                self.state, "_append_order_event", side_effect=OSError("disk")
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.data.fetch_bars.assert_not_awaited()
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertFalse(self.rows("market") or self.rows("trades"))
        self.gateway.submit.assert_not_awaited()

    async def test_late_fill_never_overwrites_a_different_active_position(self):
        order = self.pending_fill(ActionKind.ADD)
        newer = held(entry_price=104)
        self.seed(newer)
        self.state.save()
        self.gateway.position_amount.return_value = (1, 104)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], order.intent.position.position_id)
        self.assertEqual(self.state.snapshot().positions[BN], newer)
        self.gateway.submit.assert_not_awaited()

    async def test_zero_remaining_add_survives_failed_resolution_and_unknown_recheck(
        self,
    ):
        order = self.pending_fill(ActionKind.ADD)
        append = self.state._append_order_event

        def fail_resolution(event):
            if event["type"] == "resolved":
                raise OSError("disk")
            append(event)

        with patch.object(
            self.state, "_append_order_event", side_effect=fail_resolution
        ):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        self.gateway.position_amount.return_value = None
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        await self.flush()
        self.assertNotIn(BN, self.state.snapshot().positions)
        [trade] = self.rows("trades")
        self.assertEqual(trade["remaining_quantity"], 0)
        self.gateway.submit.assert_not_awaited()

    async def test_failed_resolution_restores_cooldown_even_before_final_order_recheck(
        self,
    ):
        self.long_observation()
        order = self.pending_fill(ActionKind.CLOSE)
        await self.fail_first_resolution()
        expected = NOW.timestamp() + REOPEN_COOLDOWN_SECONDS
        self.assertEqual(
            self.state.snapshot().observations[BN].earliest_open_timestamp, expected
        )
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.assertEqual(
            await self.process(now=NOW + dt.timedelta(hours=1)), ScanOutcome.PROCESSED
        )
        self.start()
        self.assertEqual(
            self.state.snapshot().observations[BN].earliest_open_timestamp, expected
        )
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["execution_id"], order.client_order_id)
        self.gateway.submit.assert_not_awaited()

    async def test_failed_resolution_keeps_first_add_average_when_recheck_has_no_amount(
        self,
    ):
        order = self.pending_fill(ActionKind.ADD)
        self.gateway.position_amount.side_effect = [(4, 103), None]
        await self.fail_first_resolution()
        self.assertEqual(self.state.snapshot().positions[BN].entry_price, 103)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        active = self.state.snapshot().positions[BN]
        self.assertEqual(
            (active.entry_price, active.dca_count, active.position_id),
            (103, 1, order.intent.position.position_id),
        )
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["average_price"], 103)

    async def test_failed_resolution_restores_partial_stop_while_order_is_pending(self):
        self.pending_fill(ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.return_value = (1, 100)
        await self.fail_first_resolution()
        self.gateway.query_order.return_value = {"status": "NEW"}
        self.assertEqual(await self.process(), ScanOutcome.PENDING)
        pos = self.state.snapshot().positions[BN]
        self.assertEqual((pos.stop_loss, pos.tp_count), (105, 1))
        self.gateway.submit.assert_not_awaited()

    async def test_flat_account_before_first_close_confirmation_still_applies_cooldown(
        self,
    ):
        self.long_observation()
        self.pending_fill(ActionKind.CLOSE)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        obs = self.state.snapshot().observations[BN]
        self.assertTrue(obs.is_reopen_cooldown_active(NOW.timestamp()))
        self.assertFalse(
            self.state.snapshot().positions or self.state.pending_symbols()
        )

    async def test_flat_account_with_only_pending_and_no_position_cannot_revive_add(
        self,
    ):
        pos = held()
        order = PreparedOrder(
            TradeIntent(ActionKind.ADD, BN, pos, 92, 10),
            1,
            92,
            100,
            account_equity=1000,
            notional=92,
            client_order_id="at-only-pending",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.start()
        self.gateway.position_amount.return_value = None
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.start()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual(row["position_id"], pos.position_id)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.submit.assert_not_awaited()

    async def test_pending_open_after_flat_snapshot_does_not_blindly_restore_exposure(
        self,
    ):
        obs = self.long_observation()
        pos = held()
        order = PreparedOrder(
            TradeIntent(ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
            1,
            100,
            100,
            account_equity=1000,
            notional=100,
            client_order_id="at-pending-open",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        self.state.save()
        self.start()
        self.gateway.query_order.return_value = {"status": "FILLED", "executedQty": "1"}
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.data.require_position_recovery.assert_called_once_with(BN)
        self.gateway.submit.assert_not_awaited()
        await self.flush()
        [row] = self.rows("trades")
        self.assertEqual((row["action"], row["position_id"]), ("OPEN", pos.position_id))

    async def test_backup_cannot_clear_a_different_position_after_old_order_ended(self):
        self.pending_fill(ActionKind.ADD)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(()), self.state.snapshot(), NOW
            )
        )
        current = held(entry_price=123)
        self.seed(current)
        self.state.save()
        self.gateway.position_amount.return_value = (2, 123)
        await self.fail_first_resolution()
        self.assertEqual(self.state.snapshot().positions.get(BN), current)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.start()
        self.assertEqual(self.state.snapshot().positions[BN], current)
        self.gateway.submit.assert_not_awaited()

    async def test_confirmed_open_releases_only_a_unique_matching_recovery(self):
        for sides in (("LONG",), ("LONG", "SHORT")):
            with self.subTest(sides=sides):
                obs = self.long_observation()
                pos = held()
                self.state.apply(StatePatch(positions=((BN, None),)))
                order = PreparedOrder(
                    TradeIntent(ActionKind.OPEN, BN, pos, 100, 10, observation=obs),
                    1,
                    100,
                    100,
                    account_equity=1000,
                    notional=100,
                    client_order_id=f"at-new-open-{len(sides)}",
                )
                self.state.remember_order(order, durable=True)
                self.state.save()
                self.start()
                data = BinanceMarketData(self.gateway, Mock())
                self.engine.strategy.data = data
                actual = [
                    {"symbol": BN, "positionSide": side, "entryPrice": 101}
                    for side in sides
                ]
                self.state.apply(
                    self.engine.strategy.positions_patch(
                        AccountPositions(tuple(actual)), self.state.snapshot(), NOW
                    )
                )
                self.assertIn(BN, data.recovery_symbols())
                self.gateway.query_order.return_value = {
                    "status": "FILLED",
                    "executedQty": "1",
                }
                self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
                self.assertEqual(
                    self.state.snapshot().positions[BN].position_id, pos.position_id
                )
                self.assertEqual(BN in data.recovery_symbols(), len(sides) > 1)
                self.gateway.position_amount.assert_not_awaited()
                self.gateway.submit.assert_not_awaited()

    async def test_opposite_exposure_is_not_cleared_by_pending_fill(self):
        self.pending_fill(ActionKind.ADD)
        data = BinanceMarketData(self.gateway, Mock())
        self.engine.strategy.data = data
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(
                    ({"symbol": BN, "positionSide": "SHORT", "entryPrice": 101},)
                ),
                self.state.snapshot(),
                NOW,
            )
        )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.assertIn(BN, data.recovery_symbols())
        self.assertNotIn(BN, self.state.snapshot().positions)
        self.gateway.submit.assert_not_awaited()
