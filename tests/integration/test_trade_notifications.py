import datetime as dt
from unittest.mock import patch

from perk_pushplus import Channel, Template

from tests.fixtures.history import BN, NOW, A, HistoryCase, bars, held, stock_position
from trading.domain.observation import Observation
from trading.domain.order import ActionKind, AshareIntent, PreparedOrder, TradeIntent
from trading.domain.position import PositionSide, StrategyTag
from trading.engine.scanner import ScanOutcome
from trading.markets.base import MarketContext
from trading.notifications import pushplus


class TradeNotificationTests(HistoryCase):
    def assert_header(self, message, title, tags, side):
        self.assertEqual(message.title, title)
        details = [s for s in message.content.splitlines() if s.startswith("- **")]
        self.assertEqual(
            details[:2], [f"- **策略：** {tags}", f"- **持仓方向：** {side}"]
        )
        self.assertEqual(message.content.count("**策略：**"), 1)

    async def confirmed_order(self, intent, remaining=None):
        order = PreparedOrder(
            intent,
            1,
            intent.price,
            intent.position.entry_price,
            ratio=intent.ratio,
            leverage=5,
            account_equity=1000,
            notional=intent.price,
            client_order_id="at-notice",
        )
        self.state.remember_order(order, durable=True)
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "origQty": "1",
        }
        self.gateway.position_amount.return_value = remaining
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.gateway.submit.assert_not_awaited()
        self.notifications.send.assert_awaited_once()
        call = self.notifications.send.await_args
        self.assertEqual(call.kwargs["channel"], "pushplus")
        return call.args[0]

    async def test_long_open_shows_the_strategy_and_direction(self):
        intent = TradeIntent(
            ActionKind.OPEN, BN, held(), 100, observation=self.long_observation()
        )
        msg = await self.confirmed_order(intent)
        self.assert_header(msg, "【BZ】TESTUSDT 开多", "BZ", "LONG")
        self.assertIn("账户余额：** 1000.00", msg.content)
        self.assertIn("仓位比例：** 10.00%", msg.content)

    async def test_short_open_keeps_basis_in_the_wechat_request(self):
        p = held(
            position_side=PositionSide.SHORT,
            strategy=(StrategyTag.BD, StrategyTag.BASIS),
            take_profit=70,
            stop_loss=115,
        )
        obs = Observation(
            name=BN,
            strategy=p.strategy,
            side=p.open_side,
            price=100,
            timestamp=NOW.timestamp(),
        )
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.OPEN, BN, p, 100, observation=obs)
        )
        with patch.object(pushplus, "_get_pushplus_client") as client:
            await pushplus.send_pushplus(msg, token="offline", secret_key="offline")
        client.return_value.send.assert_called_once()
        request = client.return_value.send.call_args.args[0]
        self.assertEqual(
            (request.channel, request.template), (Channel.WECHAT, Template.MARKDOWN)
        )
        self.assert_header(request, "【BD,Basis】TESTUSDT 开空", "BD,Basis", "SHORT")
        self.assertIn("杠杆：** 5x", request.content)
        self.assertIn("收益率：** 30.00%", request.content)

    async def test_short_add_preserves_combined_strategy_and_direction(self):
        p = held(
            position_side=PositionSide.SHORT,
            strategy=(StrategyTag.BD, StrategyTag.BASIS),
            take_profit=70,
            stop_loss=125,
        )
        self.seed(p)
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.ADD, BN, p, 112, 10), (2, 106)
        )
        self.assert_header(
            msg, "【BD,Basis,DCA】TESTUSDT 空头加仓", "BD,Basis,DCA", "SHORT"
        )
        self.assertIn("委托价格：** 112", msg.content)

    async def test_second_add_uses_the_settled_tags_only_once(self):
        p = held(strategy=(StrategyTag.BZ, StrategyTag.DCA))
        self.seed(p)
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.ADD, BN, p, 88, 10), (3, 96)
        )
        self.assert_header(msg, "【BZ,DCA*2】TESTUSDT 多头加仓", "BZ,DCA*2", "LONG")
        self.assertIn("加仓", msg.content)
        self.assertNotIn("开仓成功", msg.content)

    async def test_partial_plan_can_close_the_whole_position(self):
        p = held(close_reason="首次止盈")
        self.seed(p)
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.CLOSE, BN, p, 105, 5, 0.7, "first"), (0, 0)
        )
        self.assertEqual(msg.title, "【BZ】TESTUSDT 多头全平·首次止盈")
        self.assertIn("止盈次数：** 1", msg.content)
        self.assertIn("平仓依据：** 首次止盈", msg.content)

    async def test_unknown_reason_does_not_invent_a_stop_or_leave_a_separator(self):
        p = held()
        self.seed(p)
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.CLOSE, BN, p, 98), (0, 0)
        )
        self.assertEqual(msg.title, "【BZ】TESTUSDT 多头全平")
        self.assertNotIn("止损", msg.content)

    async def test_full_plan_with_remaining_short_is_partial(self):
        p = held(
            position_side=PositionSide.SHORT,
            strategy=(StrategyTag.BD,),
            close_reason="初始止损",
            take_profit=70,
            stop_loss=110,
        )
        self.seed(p)
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.CLOSE, BN, p, 110), (1, 100)
        )
        self.assert_header(msg, "【BD】TESTUSDT 空头部分平仓·初始止损", "BD", "SHORT")
        self.assertIn("平仓收益：** -10.00%", msg.content)
        self.assertIn("止盈次数：** 0", msg.content)

    async def test_missing_remaining_is_not_a_full_close(self):
        p = held(strategy=(StrategyTag.N,), close_reason="OI止损")
        self.seed(p)
        msg = await self.confirmed_order(TradeIntent(ActionKind.CLOSE, BN, p, 95))
        self.assertEqual(msg.title, "【N】TESTUSDT 多头平仓（余仓待确认）·OI止损")
        self.assertIn("余仓待确认", msg.content)

    async def test_late_close_never_uses_the_replacement_position(self):
        original = held(close_reason="反向信号")
        replacement = held(strategy=(StrategyTag.N,), entry_price=101)
        self.seed(replacement)
        msg = await self.confirmed_order(
            TradeIntent(ActionKind.CLOSE, BN, original, 99), (2, 101)
        )
        self.assertEqual(self.state.position(BN), replacement)
        await self.flush()
        [trade] = self.rows("trades")
        self.assertEqual(trade["close_status"], "unknown")
        self.assertEqual(msg.title, "【BZ】TESTUSDT 多头平仓（余仓待确认）·反向信号")
        self.assertIn("余仓待确认", msg.content)

    async def test_retried_partial_exit_is_not_a_later_manual_full_close(self):
        self.pending_fill(ActionKind.CLOSE, stage="first")
        self.gateway.position_amount.side_effect = [(1, 100), (0, 0)]
        await self.fail_first_resolution()
        self.notifications.send.assert_not_awaited()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.notifications.send.assert_awaited_once()
        msg = self.notifications.send.await_args.args[0]
        self.assertIn("多头部分平仓", msg.title)
        self.assertIn("止盈次数：** 1", msg.content)
        self.assertNotIn(BN, self.state.snapshot().positions)

    async def test_retried_full_close_is_not_the_next_position(self):
        self.pending_fill(ActionKind.CLOSE)
        self.gateway.position_amount.side_effect = [(0, 0), (2, 110)]
        await self.fail_first_resolution()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.notifications.send.assert_awaited_once()
        self.assertIn("多头全平", self.notifications.send.await_args.args[0].title)

    async def test_unverified_original_exit_stays_unverified_on_replay(self):
        self.pending_fill(ActionKind.CLOSE)
        self.gateway.position_amount.side_effect = [None, (0, 0)]
        await self.fail_first_resolution()
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.notifications.send.assert_awaited_once()
        self.assertIn("余仓待确认", self.notifications.send.await_args.args[0].title)

    async def open_stock(self, tags):
        self.start("AUTOA")
        p = stock_position(strategy=tags, stop_loss=60, stop_atr_sign=None)
        obs = Observation(
            name=p.name,
            strategy=tags,
            price=60,
            timestamp=NOW.timestamp() - 172800,
            side=p.open_side,
        )
        intent = AshareIntent(
            ActionKind.OPEN,
            A,
            p,
            100,
            observation=obs,
            trading_day=p.date,
            signal_return=0.25,
        )
        self.assertTrue(
            await self.engine.execute_action(
                intent, MarketContext(NOW - dt.timedelta(days=1))
            )
        )

    async def test_stock_n_open_add_and_t1_sales_keep_the_strategy(self):
        await self.open_stock((StrategyTag.BZ, StrategyTag.N))
        for price, now in [(88, NOW), (105, NOW), (55, NOW + dt.timedelta(days=1))]:
            self.data.fetch_bars.return_value = bars(price)
            self.assertEqual(await self.process(A, now), ScanOutcome.PROCESSED)
        calls = self.notifications.send.await_args_list
        self.assertEqual(
            [c.kwargs["channel"] for c in calls],
            ["wecom", "pushplus", "pushplus", "pushplus", "pushplus"],
        )
        signal, opening, add, partial, full = [c.args[0] for c in calls]
        self.assertTrue(signal.startswith("===测试**BZ,N**===\n"))
        self.assert_header(opening, "【BZ,N】测试 开仓", "BZ,N", "LONG")
        self.assertIn("价格：** 100.00", opening.content)
        self.assertIn("收益率：** 25.00%", opening.content)
        self.assert_header(add, "【BZ,N,DCA】测试 加仓", "BZ,N,DCA", "LONG")
        self.assertIn("加仓", add.content)
        self.assertEqual(partial.title, "【BZ,N,DCA】测试 部分平仓·止盈")
        self.assertIn("剩余股数：** 100", partial.content)
        self.assertIn("平仓比例：** 50.00%", partial.content)
        self.assertIn("平仓依据：** 止盈", partial.content)
        self.assertEqual(full.title, "【BZ,N,DCA】测试 全平·初始止损")
        self.assertIn("剩余股数：** 0", full.content)

    async def test_plain_stock_still_only_sends_the_wecom_signal(self):
        await self.open_stock((StrategyTag.BZ,))
        self.notifications.send.assert_awaited_once()
        self.assertEqual(self.notifications.send.await_args.kwargs["channel"], "wecom")
