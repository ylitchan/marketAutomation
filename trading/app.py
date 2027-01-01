"""装配各市场的策略、账户、行情和执行器，管理启动与退出。"""

import asyncio
import logging
import signal
import time

from dotenv import load_dotenv

from trading.config import ENV_FILE, STATE_FILES
from trading.engine.engine import TradingEngine
from trading.history.maintenance import HistoryMaintenance
from trading.markets.ashare.data import AshareMarketData
from trading.markets.ashare.executor import AshareExecutor
from trading.markets.binance.data import BinanceMarketData
from trading.markets.binance.executor import BinanceExecutor
from trading.markets.binance.gateway import BinanceGateway
from trading.markets.http import HttpSession
from trading.notifications.formatter import TradeNotification
from trading.notifications.pushplus import Notifications
from trading.scheduler import start_scheduler
from trading.state.state import TradingState
from trading.strategy.autoa.strategy import AUTOA
from trading.strategy.autobn.strategy import AUTOBN


def create_engine(market, *, state_file=None, gateway=None):
    logger = logging.getLogger(f"{market}.{time.monotonic_ns()}")
    logger.setLevel(logging.INFO)
    http = HttpSession()
    if market == "AUTOBN":
        gateway = gateway or BinanceGateway()
        data = BinanceMarketData(gateway, logger)
        strategy = AUTOBN(data)
        executor = BinanceExecutor(gateway, data, logger)
    elif market == "AUTOA":
        data = AshareMarketData(http, logger)
        strategy = AUTOA(data)
        executor = AshareExecutor()
    else:
        raise ValueError(f"未知市场:{market}")
    state = TradingState(market, state_file or STATE_FILES[market])
    notifications = Notifications(http, logger)
    if market == "AUTOBN":
        data.set_disconnect_notifier(
            lambda message: notifications.send(
                TradeNotification("币安K线WS连接异常", message), channel="pushplus"
            )
        )
    return TradingEngine(
        strategy,
        executor,
        state,
        notifications,
        http,
        logger,
    )


async def main():
    load_dotenv(ENV_FILE)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    live = create_engine("AUTOBN")
    live.initialize()
    engines = [live]
    try:
        stock = create_engine("AUTOA")
        stock.initialize()
    except Exception:
        logging.getLogger("AUTOA").exception(
            "模拟市场初始化失败，本次暂停 AUTOA，保留原始文件"
        )
    else:
        engines.append(stock)
    shutdown = asyncio.Event()
    loop = asyncio.get_running_loop()

    def handle_exit_signal(signum, _frame):
        logging.getLogger("AutoTrade").info(f"退出信号:{signum}")
        loop.call_soon_threadsafe(shutdown.set)

    signal.signal(signal.SIGINT, handle_exit_signal)
    signal.signal(signal.SIGTERM, handle_exit_signal)
    histories = tuple(engine.state.history for engine in engines)
    await asyncio.gather(
        live.executor.gateway.clock.sync(), *(history.flush() for history in histories)
    )
    scheduler = start_scheduler(engines)
    stop_maintenance = asyncio.Event()
    maintenance = asyncio.create_task(
        HistoryMaintenance(histories).run(stop_maintenance)
    )
    try:
        await shutdown.wait()
    finally:
        try:
            scheduler.shutdown(wait=False)
        except Exception:
            logging.getLogger("AutoTrade").exception("停止调度失败")
        results = await asyncio.gather(
            *(e.close() for e in engines), return_exceptions=True
        )
        stop_maintenance.set()
        await maintenance
        for result in results:
            if isinstance(result, BaseException):
                logging.getLogger("AutoTrade").error(f"退出清理失败:{result}")
