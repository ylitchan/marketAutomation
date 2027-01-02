import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

from tests.fixtures.history import BN, NOW, held
from trading.domain.market import AccountPositions
from trading.domain.order import ActionKind, ExecutionStatus, TradeIntent
from trading.domain.position import PositionSide
from trading.markets.binance.data import BinanceMarketData
from trading.markets.binance.executor import BinanceExecutor

MARKET = {
    "filterType": "MARKET_LOT_SIZE",
    "minQty": "0.05",
    "stepSize": "0.05000000",
    "maxQty": "100",
}
LOT = {"filterType": "LOT_SIZE", "minQty": "0.01", "maxQty": "200", "stepSize": "0.01"}
MINIMUM = {"filterType": "MIN_NOTIONAL", "notional": "115"}


class MarketLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gateway = Mock()
        self.api = self.gateway.market_client.rest_api
        self.api.mark_price.return_value = {"markPrice": "100"}
        self.gateway.call = AsyncMock(side_effect=lambda fn, **kw: fn(**kw))
        self.gateway.position_snapshot = AsyncMock(return_value=AccountPositions(()))
        self.gateway.positions = AsyncMock(return_value=[])
        self.gateway.position_amount = AsyncMock(return_value=(0.55, 100))
        self.gateway.account = AsyncMock(
            return_value={"available": 1234.56, "equity": 1234.56, "maintenance": 1}
        )
        self.gateway.change_leverage = AsyncMock(return_value={"leverage": 5})
        self.gateway.submit = AsyncMock(return_value={"status": "REJECTED"})
        self.logger = Mock()
        self.data = BinanceMarketData(self.gateway, self.logger)
        self.executor = BinanceExecutor(self.gateway, self.data, self.logger)
        self.open = TradeIntent(ActionKind.OPEN, BN, held(), 100)

    async def refresh(self, **fields):
        row = {
            "symbol": BN,
            "quoteAsset": "USDT",
            "status": "TRADING",
            "quantityPrecision": 3,
            "quotePrecision": 6,
        }
        self.api.exchange_information.return_value = {"symbols": [row | fields]}
        await self.data.refresh(NOW)

    async def test_above_maximum_is_rejected_not_resized_and_exact_limits_pass(self):
        await self.refresh(filters=[MARKET | {"maxQty": "1.18"}, LOT, MINIMUM])
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.change_leverage.assert_not_awaited()
        self.api.exchange_information.reset_mock()
        self.api.mark_price.reset_mock()
        self.gateway.positions.reset_mock()
        self.gateway.account.reset_mock()
        self.gateway.account.return_value["available"] = 1150
        await self.refresh(filters=[MARKET | {"maxQty": "1.15"}, LOT, MINIMUM])
        order = await self.executor.prepare(self.open)
        self.assertIsNotNone(order)
        self.assertEqual(
            (order.quantity, order.quantity_step, order.notional), (1.15, 0.05, 115)
        )
        self.api.exchange_information.assert_called_once_with()
        self.api.mark_price.assert_called_once_with(symbol=BN)
        self.gateway.positions.assert_awaited_once_with()
        self.gateway.account.assert_awaited_once_with()
        self.gateway.change_leverage.assert_awaited_once_with(BN, 5)

    async def test_intersection_disabled_market_step_and_precision_fallback(self):
        for filters, quantity, step in (
            ([LOT | {"stepSize": "0.02", "maxQty": "1.20"}, MARKET], 1.2, 0.1),
            ([MARKET | {"stepSize": "0"}, LOT | {"stepSize": "0.05"}], 1.2, 0.05),
            ([LOT | {"stepSize": "0.25"}], 1, 0.25),
            ([MARKET | {"stepSize": "0"}], 1.234, 0.001),
            ([], 1.234, 0.001),
        ):
            with self.subTest(filters=filters):
                await self.refresh(filters=filters)
                order = await self.executor.prepare(self.open)
                self.assertIsNotNone(order)
                self.assertEqual(
                    (order.quantity, order.quantity_step), (quantity, step)
                )
        await self.refresh()
        self.assertEqual(self.data.precision(BN), Decimal("0.001"))
        order = await self.executor.prepare(self.open)
        self.assertEqual((order.quantity, order.quantity_step), (1.234, 0.001))

    async def test_quantity_and_notional_minima_apply_after_rounding_before_leverage(
        self,
    ):
        for rule in (LOT | {"minQty": "1.21"}, MINIMUM | {"notional": "120.01"}):
            with self.subTest(rule=rule):
                await self.refresh(filters=[rule, MARKET])
                self.assertIsNone(await self.executor.prepare(self.open))
        await self.refresh(filters=[MINIMUM | {"notional": "5"}])
        self.gateway.account.return_value["available"] = 99
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.change_leverage.assert_not_awaited()
        self.gateway.account.return_value["available"] = 100
        order = await self.executor.prepare(self.open)
        self.assertEqual((order.quantity, order.notional), (0.1, 10))

    async def test_only_applicable_notional_bounds_limit_market_orders(self):
        band = {"filterType": "NOTIONAL", "minNotional": "80", "maxNotional": "91.99"}
        await self.refresh(filters=[MARKET, band, MINIMUM | {"applyToMarket": False}])
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.change_leverage.assert_not_awaited()
        self.gateway.account.return_value["available"] = 930
        order = await self.executor.prepare(self.open)
        self.assertEqual((order.quantity, order.notional), (0.9, 90))
        self.gateway.account.return_value["available"] = 1234.56
        await self.refresh(filters=[MARKET, band | {"applyMaxToMarket": False}])
        self.assertEqual((await self.executor.prepare(self.open)).quantity, 1.2)

    async def test_leverage_cap_does_not_round_up_or_bypass_either_minimum(self):
        await self.refresh(filters=[MARKET | {"minQty": "0.20"}])
        leverage = self.gateway.change_leverage.return_value
        leverage["maxNotionalValue"] = "19.999"
        self.assertIsNone(await self.executor.prepare(self.open))
        leverage["maxNotionalValue"] = "20"
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.account.return_value["available"] = 200
        order = await self.executor.prepare(self.open)
        self.assertEqual(
            (order.quantity, order.notional, order.quantity_step), (0.2, 20, 0.05)
        )
        await self.refresh(filters=[MARKET, MINIMUM])
        self.gateway.account.return_value["available"] = 1150
        leverage["maxNotionalValue"] = "114.999"
        self.assertIsNone(await self.executor.prepare(self.open))
        leverage["maxNotionalValue"] = "115"
        order = await self.executor.prepare(self.open)
        self.assertEqual((order.quantity, order.notional), (1.15, 115))

    async def test_add_deducts_only_same_side_exposure_and_rejects_exhausted_cap(self):
        await self.refresh(filters=[MARKET])
        for side, entry, sign in (
            (PositionSide.LONG, 115, 1),
            (PositionSide.SHORT, 85, -1),
        ):
            position = held(
                position_side=side,
                entry_price=entry,
                stop_loss=100 - 15 * sign,
                take_profit=100 + 25 * sign,
            )
            intent = TradeIntent(ActionKind.ADD, BN, position, 100, 10)
            row = {
                "symbol": BN,
                "positionSide": side.value,
                "entryPrice": str(entry),
                "positionAmt": str(sign * 0.7),
            }
            self.gateway.positions.return_value = [
                row,
                {"symbol": "OTHER", "notional": "1000"},
            ]
            leverage = self.gateway.change_leverage.return_value
            self.gateway.account.return_value["available"] = 350
            leverage["maxNotionalValue"] = "105.01"
            with self.subTest(side=side):
                order = await self.executor.prepare(intent)
                self.assertIsNotNone(order)
                self.assertEqual((order.quantity, order.notional), (0.35, 35))
                row["notional"] = str(sign * 75)
                self.assertIsNone(await self.executor.prepare(intent))
                self.gateway.account.return_value["available"] = 300
                order = await self.executor.prepare(intent)
                self.assertEqual((order.quantity, order.notional), (0.3, 30))
                leverage["maxNotionalValue"] = "84.99"
                self.assertIsNone(await self.executor.prepare(intent))
                leverage["maxNotionalValue"] = "75"
                self.assertIsNone(await self.executor.prepare(intent))

    async def test_broken_filter_cannot_reuse_looser_rules_or_prevent_exit(self):
        await self.refresh(filters=[MARKET])
        self.assertIsNotNone(await self.executor.prepare(self.open))
        for filters in (
            None,
            [None],
            [MARKET | {"stepSize": "NaN"}],
            [LOT | {"maxQty": -1}],
            [MINIMUM | {"notional": True}],
        ):
            with self.subTest(filters=filters):
                await self.refresh(filters=filters)
                self.assertIsNone(await self.executor.prepare(self.open))
                order = await self.executor.prepare(
                    TradeIntent(ActionKind.CLOSE, BN, held(), 100)
                )
                self.assertEqual((order.quantity, order.ratio), (0.55, 1))

    async def test_invalid_leverage_ceiling_is_not_unlimited(self):
        await self.refresh()
        for cap in (None, True, "0", "-1", "nan", "Infinity", "bad"):
            with self.subTest(cap=cap):
                self.gateway.change_leverage.return_value["maxNotionalValue"] = cap
                self.assertIsNone(await self.executor.prepare(self.open))

        self.logger.exception.assert_not_called()

    async def test_profit_ratio_and_small_exit_use_the_original_raw_threshold(self):
        await self.refresh(filters=[MARKET, MINIMUM])
        for amount, ratio, expected, applied in (
            (1.5, 0.7, 1.05, 0.7),
            (0.55, 0.7, 0.35, 0.7),
            (0.2, 0.5, 0.1, 0.5),
            (0.13, 0.7, 0.13, 1),
        ):
            with self.subTest(amount=amount):
                self.gateway.position_amount.return_value = (amount, 100)
                intent = TradeIntent(
                    ActionKind.CLOSE, BN, held(), 100, 10, ratio, "first"
                )
                order = await self.executor.prepare(intent)
                self.assertIsNotNone(order)
                self.assertEqual(
                    (order.quantity, order.ratio, order.quantity_step),
                    (expected, applied, 0.05),
                )
        self.gateway.change_leverage.assert_not_awaited()

    async def test_over_max_exit_warns_and_attempts_once_without_clipping_or_claiming_fill(
        self,
    ):
        await self.refresh(filters=[MARKET | {"maxQty": "0.30"}])
        for ratio, expected in ((1, 0.6372), (0.7, 0.4)):
            with self.subTest(ratio=ratio):
                self.gateway.position_amount.return_value = (0.6372, 100)
                self.logger.warning.reset_mock()
                self.gateway.submit.reset_mock()
                order = await self.executor.prepare(
                    TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, ratio)
                )
                self.assertIsNotNone(order)
                self.assertEqual((order.quantity, order.ratio), (expected, ratio))
                self.logger.warning.assert_called()
                result = await self.executor.submit(order)
                self.gateway.submit.assert_awaited_once_with(
                    BN, "SELL", "LONG", expected, "", dispatch=None
                )
                self.assertEqual(result.status, ExecutionStatus.FAILED)

    async def test_sdk_metadata_preserves_filter_fields_and_leverage_ceiling(self):
        from binance_sdk_derivatives_trading_portfolio_margin.rest_api.models import (
            ChangeUmInitialLeverageResponse,
        )
        from binance_sdk_derivatives_trading_usds_futures.rest_api.models import (
            ExchangeInformationResponse,
        )

        from trading.markets.binance.gateway import BinanceGateway

        self.gateway.call.side_effect = lambda fn, **kw: BinanceGateway.unwrap(
            ExchangeInformationResponse.from_dict(fn(**kw))
            if fn == self.api.exchange_information
            else fn(**kw)
        )
        self.gateway.change_leverage.return_value = BinanceGateway.unwrap(
            ChangeUmInitialLeverageResponse.from_dict(
                {"symbol": BN, "leverage": 5, "maxNotionalValue": "119.99"}
            )
        )
        await self.refresh(filters=[MARKET, MINIMUM])
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.account.return_value["available"] = 1150
        order = await self.executor.prepare(self.open)
        self.assertIsNotNone(order)
        self.assertEqual(
            (order.quantity, order.quantity_step, order.notional), (1.15, 0.05, 115)
        )
        await self.refresh(filters=[MARKET, MINIMUM | {"notional": "115.01"}])
        self.assertIsNone(await self.executor.prepare(self.open))

    async def test_bad_minimum_does_not_discard_valid_exit_grid_and_quantity_limit(
        self,
    ):
        await self.refresh(
            filters=[MINIMUM | {"notional": "nan"}, MARKET | {"maxQty": "0.3"}]
        )
        self.assertIsNone(await self.executor.prepare(self.open))
        self.logger.warning.reset_mock()
        order = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7)
        )
        self.assertIsNotNone(order)
        self.assertEqual((order.quantity, order.quantity_step), (0.35, 0.05))
        self.logger.warning.assert_called()

    async def test_valid_step_does_not_need_missing_precision_for_exit(self):
        await self.refresh(quantityPrecision=None, filters=[MARKET])
        close = TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7)
        order = await self.executor.prepare(close)
        self.assertIsNotNone(order)
        self.assertEqual(
            (order.quantity, order.ratio, order.quantity_step), (0.35, 0.7, 0.05)
        )

    async def test_only_max_notional_and_below_step_exit_do_not_change_strategy(self):
        await self.refresh(
            filters=[{"filterType": "NOTIONAL", "maxNotional": "32"}, MARKET]
        )
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.account.return_value["available"] = 300
        order = await self.executor.prepare(self.open)
        self.assertIsNotNone(order)
        self.assertEqual((order.quantity, order.notional), (0.3, 30))
        self.logger.warning.reset_mock()
        order = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 100)
        )
        self.assertEqual((order.quantity, order.ratio), (0.55, 1))
        self.logger.warning.assert_called()
        await self.refresh(filters=[LOT | {"stepSize": "1", "minQty": "1"}])
        self.gateway.position_amount.return_value = (1, 100)
        self.logger.warning.reset_mock()
        self.assertIsNone(
            await self.executor.prepare(
                TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7)
            )
        )
        self.logger.warning.assert_called()

    async def test_uncertain_existing_exposure_cannot_be_treated_as_zero(self):
        await self.refresh()
        row = {"symbol": BN, "positionSide": "LONG", "entryPrice": "115"}
        add = TradeIntent(ActionKind.ADD, BN, held(entry_price=115), 100, 10)
        self.gateway.change_leverage.return_value["maxNotionalValue"] = "100"
        for extra in ({}, {"notional": "NaN"}, {"positionAmt": "bad"}):
            self.gateway.positions.return_value = [row | extra]
            self.assertIsNone(await self.executor.prepare(add))
        self.logger.exception.assert_not_called()
        self.gateway.positions.return_value = [
            row | {"positionAmt": "0.8", "notional": "75"}
        ]
        self.assertIsNone(await self.executor.prepare(add))
        self.gateway.account.return_value["available"] = 200
        order = await self.executor.prepare(add)
        self.assertIsNotNone(order)
        self.assertEqual(
            (order.quantity, order.quantity_step, order.notional), (0.2, 0.001, 20)
        )

    async def test_malformed_quantity_precision_cannot_erase_an_executable_full_close(
        self,
    ):
        for digits in (True, -1, 10**30):
            with self.subTest(digits=digits):
                await self.refresh(quantityPrecision=digits)
                self.assertIsNone(await self.executor.prepare(self.open))
                order = await self.executor.prepare(
                    TradeIntent(ActionKind.CLOSE, BN, held(), 100)
                )
                self.assertIsNotNone(order)
                self.assertEqual((order.quantity, order.quantity_step), (0.55, None))
        self.gateway.change_leverage.assert_not_awaited()

    async def test_invalid_rules_are_scoped_to_one_symbol_and_reset_after_refresh(self):
        await self.refresh(filters=[MARKET])
        rows = self.api.exchange_information.return_value["symbols"]
        rows.append(
            rows[0] | {"symbol": "OTHER", "filters": [LOT | {"stepSize": True}]}
        )
        self.assertTrue(await self.data.refresh(NOW))
        order = await self.executor.prepare(self.open)
        self.assertEqual((order.quantity, order.quantity_step), (1.2, 0.05))
        other = TradeIntent(ActionKind.OPEN, "OTHER", held(name="OTHER"), 100)
        self.assertIsNone(await self.executor.prepare(other))
        rows[1]["filters"] = [LOT]
        self.assertTrue(await self.data.refresh(NOW))
        order = await self.executor.prepare(other)
        self.assertEqual((order.quantity, order.quantity_step), (1.23, 0.01))

    async def test_no_filter_partial_keeps_the_previous_executable_quantity(self):
        await self.refresh()
        self.gateway.position_amount.return_value = (1.5, 100)
        intent = TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7, "first")
        order = await self.executor.prepare(intent)
        self.assertEqual(
            (order.quantity, order.ratio, order.quantity_step), (1.049, 0.7, 0.001)
        )
        await self.refresh(filters=[MARKET])
        order = await self.executor.prepare(intent)
        self.assertEqual(
            (order.quantity, order.ratio, order.quantity_step), (1.05, 0.7, 0.05)
        )

    async def test_invalid_leverage_response_cannot_authorize_an_increase(self):
        await self.refresh(filters=[MARKET])
        for response in (
            {"leverage": 1},
            {"leverage": 5, "symbol": "OTHER"},
            {"leverage": True},
            {"leverage": 5, "maxNotionalValue": "119.999"},
        ):
            with self.subTest(response=response):
                self.gateway.change_leverage.return_value = response
                self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.submit.assert_not_awaited()

    async def test_partial_below_quantity_minimum_is_not_a_larger_sale(self):
        await self.refresh(filters=[MARKET | {"minQty": "0.4"}])
        order = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7, "first")
        )
        self.assertIsNotNone(order)
        self.assertEqual((order.quantity, order.ratio), (0.35, 0.7))
        self.logger.warning.assert_called()
        self.gateway.account.assert_not_awaited()

    async def test_existing_legal_partial_is_not_enlarged_by_filter_metadata(self):
        for digits, amount, expected in (
            (1, 3.0, 2.0),
            (2, 0.2, 0.13),
            (3, 1.5, 1.049),
            (4, 1.5, 1.0499),
        ):
            step = Decimal(1).scaleb(-digits)
            filters = [
                lot | {"stepSize": str(step), "minQty": str(step)}
                for lot in (MARKET, LOT)
            ]
            await self.refresh(quantityPrecision=digits, filters=filters)
            self.gateway.position_amount.return_value = (amount, 100)
            for side in PositionSide:
                with self.subTest(side=side, digits=digits):
                    intent = TradeIntent(
                        ActionKind.CLOSE,
                        BN,
                        held(position_side=side),
                        100,
                        10,
                        0.7,
                        "first",
                    )
                    order = await self.executor.prepare(intent)
                    self.assertEqual(
                        (order.quantity, order.ratio, order.quantity_step),
                        (expected, 0.7, float(step)),
                    )
        self.gateway.change_leverage.assert_not_awaited()

    async def test_step_and_precision_must_both_be_respected(self):
        await self.refresh(
            quantityPrecision=2, filters=[MARKET | {"stepSize": "0.015"}]
        )
        self.gateway.account.return_value["available"] = 1220
        order = await self.executor.prepare(self.open)
        self.assertIsNotNone(order)
        self.assertEqual((order.quantity, order.quantity_step), (1.2, 0.03))
        self.assertEqual(Decimal(str(order.quantity)) % Decimal("0.01"), 0)
        self.assertEqual(Decimal(str(order.quantity)) % Decimal("0.015"), 0)
        self.gateway.position_amount.return_value = (1.5, 100)
        partial = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7, "first")
        )
        self.assertEqual(partial.quantity, 1.05)

    async def test_precision_at_exact_quantity_ceiling_for_open_and_add(self):
        self.api.mark_price.return_value = {"markPrice": "96.01"}
        self.gateway.account.return_value["available"] = 1152.12
        for kind in (ActionKind.OPEN, ActionKind.ADD):
            self.gateway.positions.return_value = (
                []
                if kind == ActionKind.OPEN
                else [
                    {
                        "symbol": BN,
                        "positionSide": "LONG",
                        "entryPrice": "110",
                        "positionAmt": "2",
                    }
                ]
            )
            intent = TradeIntent(kind, BN, held(entry_price=110), 96.01, 5)
            for maximum in ("1.15", "1.20"):
                with self.subTest(kind=kind, maximum=maximum):
                    await self.refresh(filters=[MARKET | {"maxQty": maximum}])
                    self.gateway.change_leverage.reset_mock()
                    result = await self.executor.prepare(intent)
                    if maximum == "1.15":
                        self.assertIsNone(result)
                        self.gateway.change_leverage.assert_not_awaited()
                    else:
                        self.assertEqual(result.quantity, 1.2)
                        self.gateway.change_leverage.assert_awaited_once_with(BN, 5)

    async def test_malformed_other_symbol_cannot_restore_looser_limits(self):
        for other in (
            {"quoteAsset": "USDT", "symbol": "OTHER"},
            None,
            {},
            {"symbol": [], "status": "TRADING", "quoteAsset": "USDT"},
        ):
            with self.subTest(other=other):
                await self.refresh(filters=[MARKET])
                self.assertIsNotNone(await self.executor.prepare(self.open))
                [current] = self.api.exchange_information.return_value["symbols"]
                current["filters"] = [MARKET | {"maxQty": "1.15"}]
                self.api.exchange_information.return_value["symbols"].append(other)
                self.gateway.change_leverage.reset_mock()
                self.assertTrue(await self.data.refresh(NOW))
                self.assertIsNone(await self.executor.prepare(self.open))
                self.gateway.positions.return_value = [
                    {
                        "symbol": BN,
                        "positionSide": "LONG",
                        "entryPrice": "115",
                        "positionAmt": "2",
                    }
                ]
                self.assertIsNone(
                    await self.executor.prepare(
                        TradeIntent(ActionKind.ADD, BN, held(entry_price=115), 100, 10)
                    )
                )
                self.gateway.positions.return_value = []
                close = await self.executor.prepare(
                    TradeIntent(ActionKind.CLOSE, BN, held(), 100)
                )
                self.assertEqual(close.quantity, 0.55)
                self.gateway.change_leverage.assert_not_awaited()

    async def test_duplicate_contract_rows_never_enable_the_looser_rule(self):
        await self.refresh(filters=[MARKET])
        rows = self.api.exchange_information.return_value["symbols"]
        rows.insert(0, rows[0] | {"filters": [MARKET | {"maxQty": "0.95"}]})
        await self.data.refresh(NOW)
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.change_leverage.assert_not_awaited()
        close = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 100)
        )
        self.assertEqual(close.quantity, 0.55)

    def increase(self, kind, side=PositionSide.LONG, **prices):
        sign = 1 if side == PositionSide.LONG else -1
        entry = 100 + 15 * sign
        position = held(position_side=side, entry_price=entry, **prices)
        self.gateway.positions.return_value = (
            []
            if kind == ActionKind.OPEN
            else [
                {
                    "symbol": BN,
                    "positionSide": side.value,
                    "entryPrice": str(entry),
                    "positionAmt": str(2 * sign),
                }
            ]
        )
        return TradeIntent(kind, BN, position, 100, 5)

    async def test_aligned_buys_keep_original_size_at_exact_balance_boundary(self):
        for price, balance in (("96.01", 1152.12), ("99.76", 1197.12)):
            self.api.mark_price.return_value = {"markPrice": price}
            self.gateway.account.return_value["available"] = balance
            for digits, tick, expected in (
                (1, "0.1", 1.1),
                (2, "0.01", 1.19),
                (3, "0.001", 1.199),
                (3, "0.05", 1.2),
            ):
                rule = MARKET | {"stepSize": tick, "minQty": tick, "maxQty": "1.20"}
                await self.refresh(quantityPrecision=digits, filters=[rule])
                for side in PositionSide:
                    for kind in (ActionKind.OPEN, ActionKind.ADD):
                        with self.subTest(price=price, tick=tick, kind=kind, side=side):
                            intent = self.increase(
                                kind,
                                side,
                                stop_loss=70 if side == PositionSide.LONG else 130,
                                take_profit=130 if side == PositionSide.LONG else 70,
                            )
                            order = await self.executor.prepare(intent)
                            self.assertIsNotNone(order)
                            self.assertEqual(
                                (order.quantity, order.quantity_step),
                                (expected, float(tick)),
                            )
                            self.assertEqual(
                                order.notional,
                                float(Decimal(str(expected)) * Decimal(price)),
                            )

    async def test_aligned_buys_preserve_take_profit_and_stop_distance_rounding(self):
        self.gateway.account.return_value.update(equity=1259.36, available=1234.56)
        self.api.mark_price.return_value = {"markPrice": "95"}
        await self.refresh(
            quantityPrecision=3, filters=[MARKET | {"stepSize": "0.001"}]
        )
        for side, stop, target in (
            (PositionSide.LONG, 16.29, 252.42),
            (PositionSide.SHORT, 252.42, 16.29),
        ):
            for kind in (ActionKind.OPEN, ActionKind.ADD):
                with self.subTest(kind=kind, side=side):
                    order = await self.executor.prepare(
                        self.increase(kind, side, stop_loss=stop, take_profit=target)
                    )
                    self.assertIsNotNone(order)
                    self.assertEqual(order.quantity, 1.199)

    async def test_aligned_buys_cannot_use_smaller_size_to_pass_any_upper_limit(self):
        self.api.mark_price.return_value = {"markPrice": "96.01"}
        self.gateway.account.return_value["available"] = 1152.12
        rule = MARKET | {"stepSize": "0.1"}
        for kind in (ActionKind.OPEN, ActionKind.ADD):
            intent = self.increase(kind)
            for limits in (
                [rule | {"maxQty": "1.15"}],
                [rule, {"filterType": "NOTIONAL", "maxNotional": "115.211"}],
            ):
                with self.subTest(kind=kind, limits=limits):
                    self.gateway.change_leverage.reset_mock()
                    await self.refresh(quantityPrecision=1, filters=limits)
                    self.assertIsNone(await self.executor.prepare(intent))
                    self.gateway.change_leverage.assert_not_awaited()
            await self.refresh(quantityPrecision=1, filters=[rule])
            leverage = self.gateway.change_leverage.return_value
            leverage["maxNotionalValue"] = (
                "115.211" if kind == ActionKind.OPEN else "307.231"
            )
            self.assertIsNone(await self.executor.prepare(intent))
            leverage["maxNotionalValue"] = (
                "115.212" if kind == ActionKind.OPEN else "307.232"
            )
            self.assertEqual((await self.executor.prepare(intent)).quantity, 1.1)

    async def test_conflicting_contract_identity_disables_only_that_symbol_in_either_order(
        self,
    ):
        await self.refresh(filters=[MARKET])
        [contract] = self.api.exchange_information.return_value["symbols"]
        tight = {"filters": [MARKET | {"maxQty": "1.15"}]}
        other = contract | tight | {"symbol": "OTHER"}
        ok = contract | {"symbol": "OK"}
        for change in (
            {"status": "BREAK"},
            {"quoteAsset": "USDC"},
            {"status": None},
            {"quoteAsset": None},
        ):
            bad = contract | tight | change
            if None in change.values():
                del bad[next(iter(change))]
            for left, right in ((bad, contract), (contract, bad)):
                self.api.exchange_information.return_value["symbols"] = [
                    left,
                    right,
                    other,
                    ok,
                ]
                self.assertTrue(await self.data.refresh(NOW))
                self.gateway.change_leverage.reset_mock()
                for kind in (ActionKind.OPEN, ActionKind.ADD):
                    with self.subTest(kind=kind, change=change, first=left is bad):
                        self.assertIsNone(
                            await self.executor.prepare(self.increase(kind))
                        )
                        self.gateway.change_leverage.assert_not_awaited()
                self.gateway.positions.return_value = []
                self.assertIsNone(
                    await self.executor.prepare(
                        TradeIntent(ActionKind.OPEN, "OTHER", held(name="OTHER"), 100)
                    )
                )
                order = await self.executor.prepare(
                    TradeIntent(ActionKind.OPEN, "OK", held(name="OK"), 100)
                )
                self.assertEqual(order.quantity, 1.2)
        await self.refresh(filters=[MARKET])
        self.assertIsNotNone(await self.executor.prepare(self.open))

    async def test_duplicate_rules_preserve_exit_grid_and_warn_without_clipping(self):
        await self.refresh(filters=[MARKET | {"maxQty": "0.50"}])
        [contract] = self.api.exchange_information.return_value["symbols"]
        for other in (
            contract.copy(),
            contract | {"status": "BREAK"},
            contract | {"filters": [MARKET]},
        ):
            for rows in ([contract, other], [other, contract]):
                self.api.exchange_information.return_value["symbols"] = rows
                self.assertTrue(await self.data.refresh(NOW))
                for ratio, expected in ((0.7, 0.35), (1, 0.55)):
                    with self.subTest(ratio=ratio, rows=rows):
                        self.logger.warning.reset_mock()
                        order = await self.executor.prepare(
                            TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, ratio)
                        )
                        self.assertIsNotNone(order)
                        self.assertEqual(
                            (order.quantity, order.quantity_step), (expected, 0.05)
                        )
                        self.assertEqual(self.logger.warning.called, ratio == 1)
        self.gateway.change_leverage.assert_not_awaited()

    async def test_invalid_only_contract_update_cannot_revive_previous_wide_cap(self):
        await self.refresh(filters=[MARKET])
        [contract] = self.api.exchange_information.return_value["symbols"]
        del contract["status"]
        self.api.exchange_information.return_value["symbols"].append(
            contract | {"status": "BREAK"}
        )
        await self.data.refresh(NOW)
        self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.change_leverage.assert_not_awaited()
        order = await self.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7)
        )
        self.assertEqual((order.quantity, order.quantity_step), (0.35, 0.05))

    async def test_upper_bound_cannot_clip_an_aligned_plan_that_rounded_up(self):
        self.api.mark_price.return_value = {"markPrice": "95.01"}
        self.gateway.account.return_value.update(equity=1247.68, available=1234.56)
        rule = MARKET | {"stepSize": "0.001", "maxQty": "1.199"}
        await self.refresh(filters=[rule])
        for kind in (ActionKind.OPEN, ActionKind.ADD):
            with self.subTest(kind=kind):
                intent = self.increase(
                    kind, stop_loss=17.02999999999998, take_profit=250.97
                )
                self.assertIsNone(await self.executor.prepare(intent))
                self.gateway.change_leverage.assert_not_awaited()

    async def test_smaller_aligned_plan_below_minimum_is_not_enlarged(self):
        self.api.mark_price.return_value = {"markPrice": "96.01"}
        self.gateway.account.return_value["available"] = 1152.12
        for filters in (
            [MARKET | {"stepSize": "0.1", "minQty": "1.2"}],
            [MARKET | {"stepSize": "0.1"}, MINIMUM],
        ):
            with self.subTest(filters=filters):
                await self.refresh(quantityPrecision=1, filters=filters)
                self.assertIsNone(await self.executor.prepare(self.open))
        self.gateway.change_leverage.assert_not_awaited()

    async def test_exit_grid_survives_mixed_valid_and_corrupt_duplicates(self):
        await self.refresh(filters=[MARKET | {"maxQty": "0.5"}])
        [good] = self.api.exchange_information.return_value["symbols"]
        invalid = good | {"filters": None, "quantityPrecision": None}
        different = good | {"filters": [LOT | {"stepSize": "0.02"}]}
        for records in ([good, different, invalid], [invalid, different, good]):
            self.api.exchange_information.return_value["symbols"] = records
            self.assertTrue(await self.data.refresh(NOW))
            self.assertIsNone(await self.executor.prepare(self.open))
            partial = await self.executor.prepare(
                TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, 0.7)
            )
            self.assertEqual((partial.quantity, partial.quantity_step), (0.3, 0.1))
            self.logger.warning.reset_mock()
            full = await self.executor.prepare(
                TradeIntent(ActionKind.CLOSE, BN, held(), 100)
            )
            self.assertEqual(full.quantity, 0.55)
            self.logger.warning.assert_called()
        self.gateway.change_leverage.assert_not_awaited()

    async def test_cold_inactive_contract_keeps_exit_rules_without_enabling_entry(self):
        contract = {
            "symbol": BN,
            "quoteAsset": "USDT",
            "quantityPrecision": 3,
            "filters": [MARKET | {"maxQty": "0.50"}],
        }
        active = contract | {"symbol": "GOOD", "status": "TRADING", "filters": [MARKET]}
        for rows in (
            [contract, active],
            [contract],
            [contract | {"status": "BREAK"}, active],
        ):
            self.api.exchange_information.return_value = {"symbols": rows}
            data = BinanceMarketData(self.gateway, self.logger)
            executor = BinanceExecutor(self.gateway, data, self.logger)
            await data.refresh(NOW)
            self.assertNotIn(BN, data.universe())
            for kind in (ActionKind.OPEN, ActionKind.ADD):
                self.assertIsNone(await executor.prepare(self.increase(kind)))
            self.gateway.change_leverage.assert_not_awaited()
            for ratio, expected in ((0.7, 0.35), (1, 0.55)):
                with self.subTest(rows=rows, ratio=ratio):
                    self.logger.warning.reset_mock()
                    order = await executor.prepare(
                        TradeIntent(ActionKind.CLOSE, BN, held(), 100, 10, ratio)
                    )
                    self.assertIsNotNone(order)
                    self.assertEqual(
                        (order.quantity, order.quantity_step), (expected, 0.05)
                    )
                    self.assertEqual(self.logger.warning.called, ratio == 1)

    async def test_extreme_precision_cannot_cancel_a_verified_full_exit(self):
        for digits, amount in ((29, 0.55), (30, 0.55), (28, 12.34), (22, 10000000.25)):
            with self.subTest(digits=digits, amount=amount):
                self.gateway.position_amount.return_value = (amount, 100)
                self.gateway.submit.reset_mock()
                await self.refresh(quantityPrecision=digits, filters=[])
                order = await self.executor.prepare(
                    TradeIntent(ActionKind.CLOSE, BN, held(), 100)
                )
                self.assertIsNotNone(order)
                self.assertEqual(order.quantity, amount)
                await self.executor.submit(order)
                self.gateway.submit.assert_awaited_once_with(
                    BN, "SELL", "LONG", amount, "", dispatch=None
                )
        self.logger.exception.assert_not_called()
        self.gateway.account.assert_not_awaited()
        self.gateway.change_leverage.assert_not_awaited()
