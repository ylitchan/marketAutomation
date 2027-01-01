import datetime as dt
import json
import tempfile
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from openpyxl import load_workbook

from trading.clock import MARKET_TIMEZONE
from trading.domain.market import AccountPositions, MarketBars
from trading.domain.observation import Observation
from trading.domain.order import ActionKind, PreparedOrder, TradeIntent
from trading.domain.position import (
    AshareInventory,
    AsharePosition,
    OIStop,
    OrderSide,
    Position,
    PositionSide,
    StrategyTag,
    VolumeStop,
)
from trading.domain.state import StatePatch
from trading.engine import engine
from trading.engine.engine import TradingEngine
from trading.engine.scanner import ScanOutcome
from trading.history.report import rebuild_close_report
from trading.markets.ashare.executor import AshareExecutor
from trading.markets.base import MarketContext
from trading.markets.binance.data import BinanceMarketData
from trading.markets.binance.executor import BinanceExecutor
from trading.state.state import TradingState
from trading.strategy.autoa.strategy import AUTOA
from trading.strategy.autobn.strategy import AUTOBN

NOW = dt.datetime(2026, 12, 30, 10, tzinfo=MARKET_TIMEZONE)
BN, A = "TESTUSDT", "600000"


def bars(price=100, volume=5):
    return MarketBars(
        tuple(range(30)),
        (100,) * 30,
        (105,) * 30,
        (95,) * 30,
        (100,) * 29 + (price,),
        (10,) * 29 + (volume,),
    )


def held(**changes):
    values = {
        "take_profit": 125,
        "stop_loss": 85,
        "position_side": PositionSide.LONG,
        "entry_price": 100,
        "name": BN,
        "date": 20261229,
        "strategy": (StrategyTag.BZ,),
        "guard": OIStop(open_interest=100),
        "stop_atr_sign": -1,
    }
    return Position(**(values | changes))


def stock_position(*, date=20261229, **changes):
    fields = {
        "name": "测试",
        "strategy": (StrategyTag.BZ,),
        "entry_price": 100,
        "stop_loss": 85,
        "stop_atr_sign": -1,
        "take_profit": 125,
        "guard": VolumeStop(volume=10),
        "inventory": AshareInventory.initial(date),
    }
    return AsharePosition(date=date, **(fields | changes))


class HistoryCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gateway = Mock()
        self.gateway.clock.sync = AsyncMock(return_value=True)
        self.gateway.clock.now_ms.return_value = int(NOW.timestamp() * 1000)
        self.gateway.change_leverage = AsyncMock(return_value={"leverage": 5})
        self.gateway.position_amount = AsyncMock(return_value=(0, 0))
        self.gateway.submit = AsyncMock()
        self.gateway.query_order = AsyncMock()
        self.notifications = Mock(send=AsyncMock())
        self.start()

    def start(self, market="AUTOBN"):
        self.market = market
        self.path = self.root / f"{market}.json"
        if not self.path.exists():
            self.path.write_text("{}")
        self.state = TradingState(market, self.path)
        self.state.load()
        self.data = Mock()
        self.data.wait_ready = AsyncMock(return_value=True)
        self.data.fetch_bars = AsyncMock(return_value=bars())
        self.data.recovery_symbols.return_value = ()
        self.data.oi_5m = AsyncMock(
            return_value=[{"sumOpenInterest": 200, "timestamp": 1798608000000}]
        )
        self.data.oi_history = AsyncMock(
            return_value=[
                {"sumOpenInterest": 150, "timestamp": 1798608000000} for _ in range(30)
            ]
        )
        self.data.precision.return_value = Decimal("0.001")
        if market == "AUTOA":
            strategy = AUTOA(self.data)
            executor = AshareExecutor()
        else:
            strategy = AUTOBN(self.data)
            executor = BinanceExecutor(self.gateway, self.data, Mock())
        self.engine = TradingEngine(
            strategy,
            executor,
            self.state,
            self.notifications,
            Mock(),
            Mock(),
        )

    def rows(self, kind):
        directory = self.root / "logs" / self.market.lower() / kind
        return [
            json.loads(line)
            for path in sorted(directory.glob("*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def report_rows(self):
        logs = self.root / "logs"
        count = rebuild_close_report(logs)
        reports = sorted(logs.glob("close_records_????.xlsx"))
        self.assertEqual(bool(reports), bool(count))
        result = []
        for path in reports:
            with closing(load_workbook(path, read_only=True)) as book:
                sheet = book["A股" if self.market == "AUTOA" else "币安期货"]
                columns, *rows = sheet.values
                result.extend(dict(zip(columns, row, strict=True)) for row in rows)
        return result

    def seed(self, position, symbol=BN):
        self.state.apply(StatePatch(positions=((symbol, position),)))

    async def process(self, symbol=BN, now=NOW, *, exit_only=False):
        return await self.engine.process_instrument(
            symbol, MarketContext(now, exit_only=exit_only)
        )

    async def flush(self):
        await self.state.history.flush()

    def pending_fill(self, kind, *, stage=None):
        original = held(entry_price=115 if kind == ActionKind.ADD else 100)
        self.seed(original)
        price = 100 if kind == ActionKind.ADD else 110
        ratio = 0.7 if stage else 1
        intent = TradeIntent(kind, BN, original, price, 10, ratio, stage)
        order = PreparedOrder(
            intent,
            1,
            price,
            original.entry_price,
            ratio=ratio,
            account_equity=1000,
            notional=100,
            client_order_id="at-late-fill",
        )
        self.state.remember_order(order, durable=True)
        self.state.save()
        self.gateway.query_order.return_value = {
            "status": "FILLED",
            "executedQty": "1",
            "avgPrice": "100.2",
        }
        return order

    async def simulate_interrupted_receipt(self, kind, stage=None):
        self.long_observation()
        order = self.pending_fill(kind, stage=stage)
        journal = Path(self.state.journal.filename)
        saved = {}

        async def capture(*_args):
            saved["snapshot"] = self.path.read_bytes()
            saved["journal"] = journal.read_bytes() if journal.exists() else b""
            return 0, 0

        self.gateway.position_amount.side_effect = capture
        with patch.object(
            engine, "market_time", side_effect=lambda value=None: value or NOW
        ):
            self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.path.write_bytes(saved["snapshot"])
        journal.write_bytes(saved["journal"])
        self.gateway.position_amount.side_effect = None
        self.start()
        await self.flush()
        self.assertEqual(
            self.state.pending_order(BN).client_order_id, order.client_order_id
        )
        return order

    def long_observation(self):
        obs = Observation(
            name=BN,
            price=100,
            strategy=(StrategyTag.BZ,),
            timestamp=NOW.timestamp(),
            side=OrderSide.BUY,
        )
        self.state.apply(StatePatch(observations=((BN, obs),)))
        return obs

    async def fail_first_resolution(self):
        append = self.state._append_order_event

        def fail(event):
            if event["type"] == "resolved":
                raise OSError("resolution unavailable")
            append(event)

        with patch.object(self.state, "_append_order_event", side_effect=fail):
            self.assertEqual(await self.process(), ScanOutcome.FAILED)
        self.assertIsNotNone(self.state.pending_order(BN))
        self.start()

    async def restart_with_recovered_short_order(self, kind):
        previous = await self.recover_short()
        original = self.state.snapshot().positions[BN]
        intent = TradeIntent(kind, BN, original, 109, 6)
        order = PreparedOrder(
            intent,
            1,
            109,
            102,
            account_equity=1000,
            notional=109,
            client_order_id="at-recovered-short",
        )
        self.state.remember_order(order, durable=True)
        self.start()
        data = BinanceMarketData(self.gateway, Mock())
        data.fetch_bars = self.data.fetch_bars
        data.wait_ready = self.data.wait_ready
        self.engine.strategy.data = data
        self.engine.executor.market_data = data
        self.assertNotIn(BN, self.state.snapshot().positions)
        rows = [
            {
                "symbol": BN,
                "positionSide": "SHORT",
                "positionAmt": "-0.6",
                "entryPrice": "105",
            }
        ]
        self.gateway.positions = AsyncMock(return_value=rows)
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions(tuple(rows)), self.state.snapshot(), NOW
            )
        )
        self.gateway.query_order.return_value = {
            "status": "EXPIRED",
            "executedQty": "0.4",
            "avgPrice": "108.7",
        }
        self.gateway.position_amount.return_value = None
        return previous, data

    def apply_live_holding(self, quantity, entry):
        row = {
            "symbol": BN,
            "positionSide": "LONG",
            "positionAmt": quantity,
            "entryPrice": entry,
        }
        self.state.apply(
            self.engine.strategy.positions_patch(
                AccountPositions((row,)), self.state.snapshot(), NOW
            )
        )

    async def recover_short(self):
        self.data.recovery_symbols.return_value = (BN,)
        self.data.positions_for_recovery = AsyncMock(
            return_value=[{"symbol": BN, "positionSide": "SHORT", "entryPrice": "102"}]
        )
        self.assertEqual(await self.process(), ScanOutcome.PROCESSED)
        self.data.positions_for_recovery.assert_awaited_once_with(BN)
        self.data.recovery_symbols.return_value = ()
        return self.state.snapshot().positions[BN].position_id
