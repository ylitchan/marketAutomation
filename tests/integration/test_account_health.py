import asyncio
from unittest.mock import AsyncMock

from tests.fixtures.binance_time import (
    ACCOUNT,
    LEVERAGE,
    POSITIONS,
    REJECT,
    BinanceTimeCase,
)
from tests.fixtures.history import BN, NOW, held
from trading.domain.order import ActionKind, TradeIntent


class AccountHealthTests(BinanceTimeCase):
    async def prepare(self, kind=ActionKind.OPEN, **changes):
        account = {
            "accountEquity": "1000000",
            "totalAvailableBalance": "50000",
            "accountStatus": "NORMAL",
            **changes,
        }
        self.exchange.answers["GET", ACCOUNT] = [(200, account)]
        return await self.engine.executor.prepare(
            TradeIntent(kind, BN, held(entry_price=110), 100, 5)
        )

    async def test_account_total_not_um_estimate_blocks_unhealthy_open(self):
        self.exchange.positions = [
            {
                "symbol": "OTHERUSDT",
                "positionAmt": "10000",
                "positionSide": "LONG",
                "notional": "1000000",
            }
        ]
        self.assertIsNone(await self.prepare(accountMaintMargin="400000"))
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)

    async def test_low_health_also_blocks_add_without_leverage_or_submission(self):
        self.exchange.positions[0]["entryPrice"] = "110"
        self.assertIsNone(
            await self.prepare(ActionKind.ADD, accountMaintMargin="400000")
        )
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        self.assertFalse(self.exchange.orders)

    async def test_health_uses_existing_rounding_and_threshold(self):
        self.exchange.positions = []
        for total, accepted in [("300000", True), ("304900", True), ("305100", False)]:
            with self.subTest(total=total):
                order = await self.prepare(accountMaintMargin=total)
                self.assertEqual(order is not None, accepted)
                if accepted:
                    self.assertEqual(
                        (order.quantity, order.notional, order.leverage), (50, 5000, 5)
                    )

    async def test_zero_and_missing_margin_have_different_meanings(self):
        self.exchange.positions = []
        self.exchange.answers["GET", ACCOUNT] = [
            (
                200,
                {
                    "accountEquity": "1000000",
                    "totalAvailableBalance": "50000",
                    "accountMaintMargin": "0",
                },
            ),
            (200, {"accountEquity": "1000000", "totalAvailableBalance": "50000"}),
        ]
        self.assertEqual((await self.gateway.account())["maintenance"], 0)
        self.assertIsNone((await self.gateway.account())["maintenance"])

    async def test_missing_margin_only_uses_existing_estimate(self):
        self.exchange.positions = [
            {
                "symbol": "OTHERUSDT",
                "positionAmt": "100",
                "positionSide": "LONG",
                "notional": "100000000",
            }
        ]
        self.assertIsNone(await self.prepare())
        self.exchange.positions = []
        self.assertIsNotNone(await self.prepare())

    async def test_invalid_margin_does_not_look_like_available_capacity(self):
        self.exchange.positions = []
        for invalid in ("-1", "NaN", "Infinity", "", "invalid"):
            with self.subTest(invalid=invalid):
                self.assertIsNone(await self.prepare(accountMaintMargin=invalid))
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)

    async def test_invalid_equity_or_available_never_scales_an_order(self):
        self.exchange.positions = []
        for field in ("accountEquity", "totalAvailableBalance"):
            for invalid in ("-1", "0", "NaN", "Infinity"):
                with self.subTest(field=field, invalid=invalid):
                    self.assertIsNone(
                        await self.prepare(**{field: invalid}, accountMaintMargin="1")
                    )
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)

    async def test_account_disabled_for_increases_never_changes_leverage(self):
        self.exchange.positions = []
        for status in (
            "REDUCE_ONLY",
            "ACTIVE_LIQUIDATION",
            "BANKRUPTED",
            "MARGIN_CALL",
        ):
            with self.subTest(status=status):
                self.assertIsNone(
                    await self.prepare(accountStatus=status, accountMaintMargin="1")
                )
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)

    async def test_close_never_needs_a_healthy_account_to_exit(self):
        self.gateway.account = AsyncMock(
            side_effect=AssertionError("unexpected account lookup")
        )
        order = await self.engine.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 85)
        )
        self.assertEqual(order.quantity, 2)
        self.gateway.account.assert_not_awaited()
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)

    async def test_missing_total_and_incomplete_leg_do_not_prove_capacity(self):
        self.exchange.positions = [
            {"symbol": "OTHERUSDT", "positionAmt": "2", "positionSide": "LONG"}
        ]
        self.assertIsNone(await self.prepare())
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        self.assertIsNotNone(await self.prepare(accountMaintMargin="1000"))

    async def test_account_total_does_not_double_count_positions(self):
        self.exchange.positions = [
            {
                "symbol": "OTHERUSDT",
                "positionAmt": "10000",
                "positionSide": "LONG",
                "notional": "2000000",
                "maintMargin": "8000",
            }
        ]
        self.assertIsNotNone(await self.prepare(accountMaintMargin="300000"))

    async def test_negative_fallback_margin_cannot_cancel_real_exposure(self):
        self.exchange.positions = [
            {
                "symbol": "OTHERUSDT",
                "positionAmt": "2",
                "positionSide": "LONG",
                "notional": "100000",
                "maintMargin": "-2000",
            }
        ]
        self.assertIsNone(await self.prepare())
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)

    async def test_reported_leg_margin_survives_sdk_model_conversion(self):
        self.exchange.positions = [
            {
                "symbol": "OTHERUSDT",
                "positionAmt": "2",
                "positionSide": "LONG",
                "notional": "100000",
                "maintMargin": "40000",
            }
        ]
        self.assertIsNone(await self.prepare(accountEquity="100000"))
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        self.assertIsNotNone(
            await self.prepare(accountEquity="100000", accountMaintMargin="1000")
        )

    async def test_invalid_fallback_margin_never_hides_the_holding_from_close(self):
        self.exchange.positions[0]["maintMargin"] = "NaN"
        order = await self.engine.executor.prepare(
            TradeIntent(ActionKind.CLOSE, BN, held(), 85)
        )
        self.assertEqual(order.quantity, 2)
        self.assertNotIn(("GET", ACCOUNT), self.exchange.calls)

    async def test_retry_keeps_raw_leg_margin_after_clock_rejection(self):
        self.exchange.answers["GET", POSITIONS] = [REJECT]
        self.exchange.positions[0]["maintMargin"] = "22.50"
        [row] = await self.gateway.positions()
        self.assertEqual(row.get("maintMargin"), "22.50")
        self.assertEqual(self.exchange.calls.count(("GET", POSITIONS)), 2)

    async def test_concurrent_responses_never_share_margin_rows(self):
        self.exchange.answers["GET", POSITIONS] = [
            (
                200,
                [dict(self.exchange.positions[0], symbol=f"S{i}", maintMargin=str(i))],
            )
            for i in range(8)
        ]
        groups = await asyncio.gather(*(self.gateway.positions() for _ in range(8)))
        self.assertEqual(
            {(r[0]["symbol"], r[0].get("maintMargin")) for r in groups},
            {(f"S{i}", str(i)) for i in range(8)},
        )

    async def test_reported_null_status_or_leverage_limit_is_not_missing(self):
        self.exchange.positions = []
        self.assertIsNone(
            await self.prepare(accountMaintMargin="1", accountStatus=None)
        )
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        self.exchange.answers["POST", LEVERAGE] = [
            (200, {"leverage": 5, "maxNotionalValue": None})
        ]
        self.assertIsNone(await self.prepare(accountMaintMargin="1"))
        self.assertIsNotNone(await self.prepare(accountMaintMargin="1"))
        self.assertFalse(self.exchange.orders)

    async def test_sdk_must_not_erase_invalid_market_rules(self):
        self.exchange.positions = []
        endpoint = "GET", "/fapi/v1/exchangeInfo"
        contract = {
            "symbol": BN,
            "quoteAsset": "USDT",
            "status": "TRADING",
            "quantityPrecision": 3,
            "quotePrecision": 8,
        }
        lot = {
            "filterType": "MARKET_LOT_SIZE",
            "stepSize": "0.05",
            "minQty": "0.05",
            "maxQty": "100",
        }
        for filters in (
            None,
            [None],
            *[[lot | {k: None}] for k in ("minQty", "maxQty", "stepSize")],
        ):
            with self.subTest(filters=filters):
                self.exchange.answers[endpoint] = [
                    (200, {"symbols": [contract | {"filters": filters}]})
                ]
                self.assertTrue(await self.data.refresh(NOW))
                self.assertIsNone(await self.prepare(accountMaintMargin="1"))
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        self.exchange.answers[endpoint] = [
            (200, {"symbols": [contract | {"filters": [lot]}]})
        ]
        self.assertTrue(await self.data.refresh(NOW))
        order = await self.prepare(accountMaintMargin="1")
        self.assertEqual((order.quantity, order.quantity_step), (50, 0.05))
        self.assertFalse(self.exchange.orders)

    async def test_reported_funds_must_not_round_up_before_checking_the_grid(self):
        self.exchange.positions = []
        for available, expected in (
            ("1199.99999999999999", 1.199),
            ("1200.00000000", 1.2),
        ):
            with self.subTest(available=available):
                order = await self.prepare(
                    totalAvailableBalance=available, accountMaintMargin="0"
                )
                self.assertIsNotNone(order)
                self.assertEqual(order.quantity, expected)
        self.assertFalse(self.exchange.orders)

    async def test_explicit_null_margin_is_not_an_absent_field(self):
        self.exchange.positions = []
        self.assertIsNone(await self.prepare(accountMaintMargin=None))
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        self.assertIsNotNone(await self.prepare())

    async def test_corrupt_leg_cannot_be_substituted_for_missing_maintenance(self):
        row = {
            "symbol": "OTHERUSDT",
            "positionAmt": "1",
            "positionSide": "LONG",
            "notional": "1000",
            "maintMargin": None,
        }
        self.exchange.positions = [row]
        self.assertIsNone(await self.prepare())
        self.assertNotIn(("POST", LEVERAGE), self.exchange.calls)
        del row["maintMargin"]
        self.assertIsNotNone(await self.prepare())

    async def test_health_keeps_last_reported_decimal_across_rounding_boundary(self):
        for kind in (ActionKind.OPEN, ActionKind.ADD):
            self.exchange.positions = (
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
            for margin, allowed in (
                ("305000.00000017", True),
                ("305000.00000018", False),
                ("305000.00000019", False),
            ):
                with self.subTest(kind=kind, margin=margin):
                    self.exchange.calls.clear()
                    order = await self.prepare(
                        kind,
                        accountEquity="1000000.00000059",
                        accountMaintMargin=margin,
                    )
                    self.assertEqual(order is not None, allowed)
                    self.assertEqual(
                        self.exchange.calls.count(("POST", LEVERAGE)), int(allowed)
                    )
                    self.assertFalse(self.exchange.orders)

    async def test_missing_total_preserves_reported_leg_precision(self):
        for margin, allowed in (
            ("304980.00000017", True),
            ("304980.00000018", False),
            ("304980.00000019", False),
        ):
            with self.subTest(margin=margin):
                self.exchange.positions = [
                    {
                        "symbol": "OTHERUSDT",
                        "positionSide": "LONG",
                        "positionAmt": "1",
                        "maintMargin": margin,
                    }
                ]
                self.exchange.calls.clear()
                order = await self.prepare(accountEquity="1000000.00000059")
                self.assertEqual(order is not None, allowed)
                self.assertEqual(
                    self.exchange.calls.count(("POST", LEVERAGE)), int(allowed)
                )
                self.assertFalse(self.exchange.orders)
