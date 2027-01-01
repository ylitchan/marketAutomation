import asyncio
import atexit
import logging
import signal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from trading import app, config
from trading.markets.ashare.executor import AshareExecutor
from trading.markets.binance.executor import BinanceExecutor


class ApplicationTests(unittest.IsolatedAsyncioTestCase):
    def test_default_paths_and_independent_market_state(self):
        root = Path(__file__).resolve().parents[2]
        gateway = Mock()
        live = app.create_engine("AUTOBN", gateway=gateway)
        stock = app.create_engine("AUTOA")
        self.assertEqual(config.ENV_FILE, root / ".env")
        self.assertEqual(config.BINANCE_REQUEST_LOG, root / "binance_requests.log")
        self.assertIsInstance(live.executor, BinanceExecutor)
        self.assertIsInstance(stock.executor, AshareExecutor)
        self.assertIs(live.executor.gateway, gateway)
        self.assertIs(live.strategy.data.gateway, gateway)
        gateway.assert_not_called()
        self.assertIsNot(live.state, stock.state)
        for engine, filename, market in [
            (live, "alert_all.json", "autobn"),
            (stock, "alert_all_A.json", "autoa"),
        ]:
            with self.subTest(market=market):
                self.assertEqual(Path(engine.state.filename), root / filename)
                self.assertEqual(
                    Path(engine.state.journal.filename),
                    root / (filename + ".orders.jsonl"),
                )
                self.assertEqual(engine.state.history.root, root / "logs" / market)

    async def test_main_schedules_both_markets_and_stops_before_exit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        engines = {}
        for name in ("AUTOBN", "AUTOA"):
            path = root / f"{name}.json"
            path.write_text("{}", encoding="utf-8")
            engine = app.create_engine(name, state_file=path, gateway=Mock())
            engine.notifications.send = AsyncMock()
            engine.strategy.data.close = AsyncMock()
            engines[name] = engine
        sync = engines["AUTOBN"].executor.gateway.clock.sync = AsyncMock(
            return_value=False
        )
        handlers = {}
        scheduler = Mock()
        scheduler.start.side_effect = lambda: handlers[signal.SIGTERM](
            signal.SIGTERM, None
        )
        with (
            patch.object(app, "load_dotenv") as env,
            patch.object(app, "create_engine", side_effect=engines.__getitem__),
            patch.object(atexit, "register") as register,
            patch.object(logging, "basicConfig"),
            patch.object(signal, "signal", side_effect=handlers.__setitem__),
            patch(
                "trading.scheduler.AsyncIOScheduler", return_value=scheduler
            ) as create,
        ):
            await asyncio.wait_for(app.main(), 5)
        env.assert_called_once_with(config.ENV_FILE)
        sync.assert_awaited_once_with()
        create.assert_called_once_with(timezone="Asia/Shanghai")
        scheduler.start.assert_called_once_with()
        scheduler.shutdown.assert_called_once_with(wait=False)
        self.assertEqual(scheduler.add_job.call_count, 4)
        for index, (market, hours, days, hour, minute) in enumerate(
            [("AUTOBN", "*", "*", 8, 0), ("AUTOA", "09-15", "mon-fri", 15, 6)]
        ):
            engine = engines[market]
            scan, daily = scheduler.add_job.call_args_list[index * 2 : index * 2 + 2]
            self.assertEqual(scan.args, (engine.run_market_cycle, "cron"))
            self.assertEqual(daily.args, (engine.push_daily_report, "cron"))
            self.assertEqual((scan.kwargs["hour"], scan.kwargs["minute"]), (hours, "*"))
            self.assertEqual(
                (daily.kwargs["hour"], daily.kwargs["minute"]), (hour, minute)
            )
            for job in (scan, daily):
                self.assertEqual(job.kwargs["day_of_week"], days)
                self.assertEqual(job.kwargs["max_instances"], 1)
                self.assertTrue(job.kwargs["coalesce"])
            register.assert_any_call(engine.state.save)
            engine.strategy.data.close.assert_awaited_once_with()
            engine.notifications.send.assert_not_awaited()
