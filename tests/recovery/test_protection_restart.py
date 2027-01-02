import asyncio
import datetime as dt
import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from tests.fixtures.history import BN, NOW, A, HistoryCase, bars, held, stock_position
from trading.domain.position import OIStop, PositionSide, StrategyTag, VolumeStop
from trading.markets.base import MarketContext
from trading.state.state import TradingState


def narrow_bars(price):
    sample = bars()
    count = len(sample)
    return replace(
        sample,
        opens=(price,) * count,
        highs=(price + 1,) * count,
        lows=(price - 1,) * count,
        closes=(price,) * count,
    )


class ProtectionRestartTests(HistoryCase):
    def start(self, market="AUTOBN"):
        super().start(market)
        self.data.bootstrap = AsyncMock()
        self.data.universe.return_value = ()
        self.data.positions_snapshot.return_value = None
        self.data.context = AsyncMock(return_value=MarketContext(NOW))
        self.data.begin_slot = AsyncMock(side_effect=lambda symbols, deadline: symbols)
        self.data.end_slot = AsyncMock()

    async def test_gap_after_restart_closes_both_sides_instead_of_adding(self):
        self.seed(held(stop_atr_sign=None))
        self.seed(
            held(
                name="SHORT",
                position_side=PositionSide.SHORT,
                strategy=(StrategyTag.BD,),
                take_profit=75,
                stop_loss=115,
                stop_atr_sign=None,
                guard=OIStop(open_interest=0),
            ),
            "SHORT",
        )
        self.state.save()
        await self.engine.run_market_cycle(NOW)
        self.gateway.submit.assert_not_awaited()
        self.assertEqual(self.state.position(BN).stop_loss, 90)
        self.assertEqual(self.state.position("SHORT").stop_loss, 110)
        self.start()
        restored = self.state.snapshot().positions
        quotes = {
            BN: replace(bars(89), lows=(95,) * 29 + (89,)),
            "SHORT": replace(bars(111), highs=(105,) * 29 + (111,)),
        }
        self.data.fetch_bars.side_effect = lambda symbol, _: quotes[symbol]
        self.gateway.position_amount.return_value = (1, 100)
        self.gateway.positions = AsyncMock(
            return_value=[
                {
                    "symbol": symbol,
                    "positionSide": side,
                    "positionAmt": size,
                    "entryPrice": 100,
                }
                for symbol, side, size in ((BN, "LONG", 1), ("SHORT", "SHORT", -1))
            ]
        )
        self.gateway.account = AsyncMock(
            return_value={"equity": 1000, "available": 1000, "maintenance": 0}
        )
        self.gateway.call = AsyncMock(
            side_effect=lambda _, symbol: {"markPrice": quotes[symbol].price}
        )
        self.gateway.submit.return_value = {"status": "REJECTED"}
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertCountEqual(
            [call.args[:3] for call in self.gateway.submit.await_args_list],
            [(BN, "SELL", "LONG"), ("SHORT", "BUY", "SHORT")],
        )
        self.assertEqual(
            (restored[BN].stop_atr_sign, restored["SHORT"].stop_atr_sign), (-1, 1)
        )
        self.assertFalse(self.rows("trades"))

    async def test_oi_only_update_survives_loss_of_hourly_data(self):
        self.seed(held(tp_count=1, stop_loss=95))
        self.state.save()
        self.data.recovery_symbols.return_value = (BN,)
        await self.engine.run_market_cycle(NOW)
        self.assertEqual(self.state.position(BN).guard.open_interest, 135)
        self.gateway.submit.assert_not_awaited()
        self.start()
        self.data.oi_history.side_effect = TimeoutError()
        self.data.oi_5m.return_value = [{"sumOpenInterest": 120}]
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "1"}
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual([r["close_reason"] for r in self.rows("trades")], ["OI止损"])
        self.assertIsNone(self.state.position(BN))

    async def test_rail_only_change_survives_slot_cleanup_error(self):
        self.seed(held(stop_atr_sign=None, stop_loss=95))
        self.state.save()
        self.data.recovery_symbols.return_value = (BN,)
        self.data.end_slot.side_effect = RuntimeError("slot cleanup")
        await self.engine.run_market_cycle(NOW)
        self.engine.logger.exception.assert_called_once()
        self.start()
        self.assertEqual(self.state.position(BN).stop_atr_sign, -1)
        self.assertEqual(len(self.rows("market")), 1)

    async def test_small_target_changes_share_one_replacement_per_cycle(self):
        for symbol in (BN, "OTHER"):
            self.seed(held(name=symbol, stop_loss=95), symbol)
        self.state.save()
        with patch("os.replace", wraps=os.replace) as swap:
            for minute in range(2):
                await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=minute))
                self.assertEqual(swap.call_count, minute + 1)
        self.start()
        for symbol in (BN, "OTHER"):
            self.assertAlmostEqual(
                self.state.position(symbol).take_profit, 124.99500025
            )
        self.gateway.submit.assert_not_awaited()

    async def test_equal_position_and_expired_observation_do_not_write(self):
        self.long_observation()
        self.seed(held(name="KEEP", stop_loss=95, take_profit=100), "KEEP")
        self.state.save()
        self.data.universe.return_value = (BN,)
        self.data.fetch_bars.return_value = bars(99)
        with patch("os.replace", wraps=os.replace) as swap:
            await self.engine.run_market_cycle(NOW + dt.timedelta(days=2))
            swap.assert_not_called()
        self.assertNotIn(BN, self.state.snapshot().observations)
        self.assertEqual([r["symbol"] for r in self.rows("market")], ["KEEP"])
        self.gateway.submit.assert_not_awaited()

    async def test_ashare_rail_and_target_survive_alongside_a_sale(self):
        self.start("AUTOA")
        stock = stock_position(guard=VolumeStop(volume=1), stop_atr_sign=None)
        self.seed(stock, A)
        self.seed(stock_position(), "600001")
        self.state.save()
        await self.engine.run_market_cycle(NOW)
        self.start("AUTOA")
        self.assertIsNone(self.state.position("600001"))
        active = self.state.position(A)
        self.assertEqual(
            (active.stop_loss, active.stop_atr_sign, active.take_profit),
            (90, -1, 124.975),
        )
        self.assertEqual(active.inventory, stock.inventory)
        await self.flush()
        self.assertEqual([r["symbol"] for r in self.rows("trades")], ["600001"])

    async def test_cancelled_cycle_preserves_fill_pending_order_and_no_fill(self):
        for symbol in (BN, "PENDING", "EXIT"):
            self.seed(held(name=symbol), symbol)
        self.state.save()
        stop = replace(bars(89), highs=(105,) * 29 + (111,), lows=(95,) * 29 + (89,))
        self.data.fetch_bars.side_effect = lambda symbol, _: (
            bars() if symbol == BN else stop
        )
        exit_amounts = iter(((1, 100), (0, 0)))
        self.gateway.position_amount.side_effect = lambda symbol, _: (
            next(exit_amounts) if symbol == "EXIT" else (1, 100)
        )

        def submit(symbol, *args, **kwargs):
            if symbol == "PENDING":
                return {"status": "NEW"}
            cycle.cancel()
            return {"status": "FILLED", "executedQty": "1"}

        self.gateway.submit.side_effect = submit
        self.gateway.query_order.return_value = {"status": "NEW"}
        cycle = asyncio.create_task(self.engine.run_market_cycle(NOW))
        with self.assertRaises(asyncio.CancelledError):
            await cycle
        pending_id = self.state.pending_order("PENDING").client_order_id
        self.start()
        self.assertIsNone(self.state.position("EXIT"))
        self.assertEqual(
            self.state.pending_order("PENDING").client_order_id, pending_id
        )
        self.assertEqual(self.state.position(BN).stop_loss, 90)
        self.data.wait_ready.return_value = False
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.gateway.query_order.assert_awaited_with("PENDING", pending_id)
        self.assertEqual(self.gateway.submit.await_count, 2)
        self.assertEqual([r["symbol"] for r in self.rows("trades")], ["EXIT"])

    async def test_failed_save_is_local_and_retry_does_not_reopen_a_later_exit(self):
        self.seed(held())
        self.seed(held(name="TARGET", stop_loss=95), "TARGET")
        self.seed(held(name="KEEP", stop_loss=95, take_profit=100), "KEEP")
        self.state.save()
        self.data.fetch_bars.return_value = bars(99)
        with (
            patch("os.replace", side_effect=OSError("disk")),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        self.assertFalse(self.state.can_increase(BN))
        self.assertFalse(self.state.can_increase("TARGET"))
        self.assertTrue(self.state.can_increase("KEEP"))
        self.assertEqual(len(self.rows("market")), 3)
        self.data.fetch_bars.side_effect = lambda symbol, _: (
            replace(bars(89), lows=(95,) * 29 + (89,)) if symbol == BN else None
        )
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "1"}
        with (
            patch.object(self.state, "serialize", side_effect=ValueError("encode")),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=1))
        self.assertEqual([r["symbol"] for r in self.rows("trades")], [BN])
        interrupted = TradingState("AUTOBN", self.path)
        interrupted.load()
        self.assertIsNone(interrupted.position(BN))
        self.assertFalse(self.state.can_increase("TARGET"))
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=2))
        self.assertTrue(self.state.can_increase("TARGET"))
        self.start()
        self.assertAlmostEqual(self.state.position("TARGET").take_profit, 124.9975)
        self.assertIsNone(self.state.position(BN))
        self.gateway.submit.assert_awaited_once()

    async def test_snapshot_failure_does_not_block_a_durable_partial_fill(self):
        self.seed(held())
        self.seed(held(name="TAKE"), "TAKE")
        self.state.save()
        self.data.fetch_bars.side_effect = lambda symbol, _: bars(
            105 if symbol == "TAKE" else 100
        )
        self.gateway.position_amount.side_effect = [(10, 100), (3, 100)]
        self.gateway.submit.return_value = {"status": "FILLED", "executedQty": "7"}
        with (
            patch("os.replace", side_effect=OSError("disk")),
            self.assertLogs(level="ERROR"),
        ):
            await self.engine.run_market_cycle(NOW)
        self.assertFalse(self.state.can_increase(BN))
        self.assertTrue(self.state.can_increase("TAKE"))
        self.start()
        active = self.state.position("TAKE")
        self.assertEqual(
            (active.tp_count, active.stop_loss, active.take_profit), (1, 102.5, 110.25)
        )
        self.assertEqual([r["close_status"] for r in self.rows("trades")], ["partial"])

    async def test_tightening_before_valid_add_does_not_freeze_or_overwrite_fill(self):
        self.start("AUTOA")
        self.seed(stock_position(guard=VolumeStop(volume=1)), A)
        self.state.save()
        self.data.fetch_bars.return_value = replace(bars(89), lows=(95,) * 29 + (89,))
        with patch("os.replace", wraps=os.replace) as swap:
            await self.engine.run_market_cycle(NOW)
            swap.assert_not_called()
        self.start("AUTOA")
        active = self.state.position(A)
        self.assertEqual(
            (active.inventory.shares, active.entry_price, active.dca_count),
            (200, 94.5, 1),
        )
        self.assertAlmostEqual(active.stop_loss, 87.3)
        self.assertAlmostEqual(active.take_profit, 99.35)
        self.assertEqual([r["action"] for r in self.rows("trades")], ["ADD"])

    async def test_restart_keeps_long_and_short_price_stops_instead_of_adding(self):
        self.seed(held(tp_count=1))
        sell = held(
            name="SHORT",
            position_side=PositionSide.SHORT,
            tp_count=1,
            take_profit=75,
            stop_loss=115,
            stop_atr_sign=1,
            guard=None,
        )
        self.seed(sell, "SHORT")
        self.state.save()
        await self.cycle({BN: bars(104), "SHORT": bars(96)})
        self.assertEqual(self.state.position(BN).stop_loss, 102)
        self.assertEqual(self.state.position("SHORT").stop_loss, 98)
        self.assertEqual([row["intent"] for row in self.rows("market")], [None, None])

        self.start()
        self.gateway.position_amount.return_value = (1, 100)
        self.gateway.positions = AsyncMock(
            return_value=[
                {
                    "symbol": BN,
                    "positionSide": "LONG",
                    "entryPrice": 100,
                    "positionAmt": 1,
                },
                {
                    "symbol": "SHORT",
                    "positionSide": "SHORT",
                    "entryPrice": 100,
                    "positionAmt": -1,
                },
            ]
        )
        self.gateway.account = AsyncMock(
            return_value={"available": 1000, "equity": 1000, "maintenance": 1}
        )
        self.gateway.call = AsyncMock(
            side_effect=lambda _, symbol: {"markPrice": 96 if symbol == BN else 104}
        )
        self.gateway.submit.return_value = {"status": "REJECTED"}
        await self.cycle({BN: narrow_bars(96), "SHORT": narrow_bars(104)}, 1)
        actions = {row["symbol"]: row["intent"] for row in self.rows("market")[2:]}
        self.assertCountEqual(
            [call.args[:3] for call in self.gateway.submit.await_args_list],
            [(BN, "SELL", "LONG"), ("SHORT", "BUY", "SHORT")],
        )
        self.assertEqual(actions, {BN: "CLOSE", "SHORT": "CLOSE"})

    async def test_failed_resolution_keeps_confirmed_partial_fill_not_old_protection(
        self,
    ):
        self.seed(held())
        self.seed(held(name="OTHER"), "OTHER")
        self.state.save()
        self.gateway.position_amount.side_effect = [(1, 100), (0.3, 100)]
        self.gateway.submit.return_value = {
            "status": "FILLED",
            "executedQty": "0.7",
            "avgPrice": "105",
        }
        append = self.state.journal.append

        def fail_resolution(event):
            if event["type"] == "resolved":
                raise OSError("resolution")
            append(event)

        with patch.object(self.state.journal, "append", side_effect=fail_resolution):
            await self.cycle({BN: bars(105), "OTHER": bars()})
        self.start()
        self.assertIsNotNone(self.state.pending_order(BN).confirmed_trade)
        current = self.state.position(BN)
        self.assertEqual((current.tp_count, current.stop_loss), (1, 102.5))
        self.assertAlmostEqual(current.take_profit, 110.25)
        self.assertEqual(self.state.position("OTHER").stop_loss, 90)
        self.gateway.position_amount.side_effect = None
        self.gateway.position_amount.return_value = (0.3, 100)
        self.gateway.query_order.return_value = self.gateway.submit.return_value
        await self.cycle({}, 1)
        self.start()
        self.assertIsNone(self.state.pending_order(BN))
        self.assertEqual(self.state.position(BN), current)
        self.assertEqual(len(self.rows("trades")), 1)
        self.gateway.submit.assert_awaited_once()

    async def test_rejected_close_saves_new_stop_once_in_resolution(self):
        self.seed(held(stop_atr_sign=1))
        self.state.save()
        self.gateway.position_amount.return_value = (1, 100)
        self.gateway.submit.return_value = {"status": "REJECTED"}
        await self.cycle({BN: bars(99)})
        self.start()
        self.assertEqual(self.state.position(BN).stop_loss, 110)
        self.assertFalse(self.state.pending_symbols() or self.rows("trades"))
        events = Path(self.state.journal.filename).read_bytes().splitlines()
        self.assertEqual(
            [json.loads(line)["type"] for line in events], ["pending", "resolved"]
        )

    async def test_stock_snapshot_encoding_failure_preserves_history_and_retries(self):
        self.start("AUTOA")
        self.seed(stock_position(guard=VolumeStop(volume=1)), A)
        self.state.save()
        with (
            patch(
                "trading.state.state.replace_snapshot",
                side_effect=UnicodeError("cannot encode"),
            ),
            self.assertLogs(level="ERROR"),
        ):
            await self.cycle({A: bars()})
        self.assertFalse(self.state.can_increase(A))
        self.assertEqual([r["symbol"] for r in self.rows("market")], [A])
        await self.cycle({}, 1)
        self.assertTrue(self.state.can_increase(A))
        self.start("AUTOA")
        self.assertEqual(self.state.position(A).stop_loss, 90)

    async def test_new_recovery_id_alone_does_not_restore_a_position(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "SHORT", "entryPrice": "102"}]
        )
        await self.cycle({BN: bars()})
        recovered = self.state.position(BN)
        self.start()
        self.assertEqual(
            self.state.snapshot().recovery_ids[BN, PositionSide.SHORT],
            recovered.position_id,
        )
        self.assertIsNone(self.state.position(BN))
        self.assertFalse(self.rows("trades"))

    async def cycle(self, quotes, minute=0):
        self.data.fetch_bars.side_effect = lambda symbol, context: quotes.get(symbol)
        await self.engine.run_market_cycle(NOW + dt.timedelta(minutes=minute))

    async def test_stock_default_rail_selected_before_add_replays_from_prior_snapshot(
        self,
    ):
        self.start("AUTOA")
        self.seed(stock_position(guard=VolumeStop(volume=1), stop_atr_sign=None), A)
        self.state.save()
        self.data.fetch_bars.return_value = replace(bars(89), lows=(95,) * 29 + (89,))
        await self.engine.run_market_cycle(NOW)
        self.assertEqual([row["action"] for row in self.rows("trades")], ["ADD"])
        self.start("AUTOA")
        active = self.state.position(A)
        self.assertEqual(
            (active.stop_atr_sign, active.entry_price, active.inventory.shares),
            (-1, 94.5, 200),
        )
        self.assertEqual(active.inventory.sellable(20261230), 100)
        self.state.save()
        self.start("AUTOA")
        await self.flush()
        self.assertEqual(self.state.position(A), active)
        self.assertEqual(len(self.rows("trades")), 1)

    async def test_stock_unset_rail_cannot_be_replaced_by_breakout_rail_on_restart(
        self,
    ):
        self.start("AUTOA")
        self.seed(stock_position(guard=VolumeStop(volume=1), stop_atr_sign=None), A)
        self.state.save()
        self.data.fetch_bars.return_value = replace(bars(89), lows=(95,) * 29 + (89,))
        await self.engine.run_market_cycle(NOW)
        path = Path(self.state.journal.filename)
        event = json.loads(path.read_bytes())
        for section in (event["trade"], event["trade"]["before"], event["position"]):
            section["stop_atr_sign"] = 1
        path.write_text(json.dumps(event) + "\n", encoding="utf8")
        with self.assertRaises(ValueError):
            TradingState("AUTOA", self.path).load()
