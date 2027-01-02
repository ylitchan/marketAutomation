from tests.fixtures.history import BN, HistoryCase, held
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.engine.scanner import ScanOutcome


class FillDisplayTests(HistoryCase):
    async def exit(self, response):
        original = held(close_reason="止盈")
        self.seed(original)
        intent = TradeIntent(ActionKind.CLOSE, BN, original, 101)
        order = PreparedOrder(intent, 10, 101, 100, client_order_id="offline-close")
        self.state.remember_order(order, durable=True)
        self.gateway.query_order.return_value = response
        self.gateway.position_amount.return_value = (0, 0)
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.gateway.submit.assert_not_awaited()
        self.notifications.send.assert_awaited_once()
        await self.flush()
        [trade] = self.rows("trades")
        [report] = self.report_rows()
        return self.notifications.send.await_args.args[0].content, trade, report

    async def test_signal_and_fill_can_have_opposite_returns(self):
        text, trade, report = await self.exit(
            {"status": "FILLED", "executedQty": "10", "avgPrice": "99.5"}
        )
        self.assertEqual((trade["signal_price"], trade["fill_price"]), (101, 99.5))
        self.assertEqual((report["平仓价格"], report["平仓盈亏(USDT/CNY)"]), (101, 10))
        self.assertIn("策略触发价：** 101", text)
        self.assertIn("成交均价：** 99.5", text)
        self.assertIn("实际成交量：** 10", text)
        self.assertIn("策略毛盈亏：** 10", text)
        self.assertNotIn("净盈亏", text)

    async def test_unreported_fill_cannot_use_the_planned_quantity_or_signal_price(
        self,
    ):
        text, trade, report = await self.exit({"status": "FILLED", "origQty": "10"})
        self.assertIsNone(trade["quantity"])
        self.assertIsNone(trade["fill_price"])
        self.assertEqual(report["平仓数量"], 10)
        self.assertIn("成交均价：** 未知", text)
        self.assertIn("实际成交量：** 未知", text)

    async def test_partial_execution_does_not_display_the_full_plan_as_a_fill(self):
        text, trade, report = await self.exit(
            {
                "status": "EXPIRED",
                "origQty": "10",
                "executedQty": "3",
                "cumQuote": "294",
            }
        )
        self.assertEqual(
            (trade["order_quantity"], trade["quantity"], trade["fill_price"]),
            (10, 3, 98),
        )
        self.assertEqual(report["平仓数量"], 3)
        self.assertIn("委托数量：** 10", text)
        self.assertIn("实际成交量：** 3", text)
        self.assertIn("成交均价：** 98", text)

    async def test_replay_displays_the_saved_fill_not_the_later_order_response(self):
        self.pending_fill(ActionKind.CLOSE)
        self.gateway.query_order.side_effect = [
            {"status": "FILLED", "avgPrice": "97.5", "executedQty": "1"},
            {"status": "FILLED", "avgPrice": "99", "executedQty": "2"},
        ]
        await self.fail_first_resolution()
        self.notifications.send.assert_not_awaited()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.notifications.send.assert_awaited_once()
        text = self.notifications.send.await_args.args[0].content
        self.assertIn("成交均价：** 97.5", text)
        self.assertIn("实际成交量：** 1", text)
        self.assertIn("策略毛盈亏：** 10", text)
        self.assertNotIn("成交均价：** 99", text)

    async def test_open_fill_price_is_not_the_order_mark(self):
        intent = TradeIntent(
            ActionKind.OPEN, BN, held(), 110, observation=self.long_observation()
        )
        order = PreparedOrder(
            intent,
            1,
            110,
            110,
            account_equity=10000,
            notional=110,
            client_order_id="offline-open",
        )
        self.state.remember_order(order, durable=True)
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "avgPrice": "109.5",
            "executedQty": "1",
        }
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.notifications.send.assert_awaited_once()
        text = self.notifications.send.await_args.args[0].content
        self.assertIn("成交均价：** 109.5", text)
        self.assertIn("实际成交量：** 1", text)
        self.assertIn("委托价格：** 110", text)
