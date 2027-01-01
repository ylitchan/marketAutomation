import asyncio
import logging
from uuid import uuid4

from binance_common.configuration import ConfigurationWebSocketStreams
from binance_sdk_derivatives_trading_usds_futures.websocket_streams.websocket_streams import (
    DerivativesTradingUsdsFuturesWebSocketStreams,
)


class BinanceKlineStream(DerivativesTradingUsdsFuturesWebSocketStreams):
    """官方SDK连接/接收/回执能力的批次适配；不使用SDK逐币订阅及全局订阅表。"""

    def __init__(self, on_message):
        super().__init__(
            ConfigurationWebSocketStreams(stream_url="wss://fstream.binance.com/stream")
        )
        self._on_kline = on_message
        self._background = set()
        self._connection = None
        self._intentional_close = False
        self._command_lock = asyncio.Lock()
        self.disconnected = asyncio.Event()

    async def open(self):
        # 仅建立market路由；public/private不是日K所需连接。
        await asyncio.wait_for(
            self.connect(
                self.configuration.stream_url, self.configuration, url_paths=["market"]
            ),
            8,
        )
        if len(self.connections) != 1:
            raise ConnectionError("SDK未建立market连接")
        self._connection = self.connections[0]

    async def receive_loop(self, connection):
        task = asyncio.current_task()
        self._background.add(task)
        try:
            await super().receive_loop(connection)
        except Exception:
            logging.getLogger("AutoTrade.WS").exception("官方SDK行情接收失败")
        finally:
            self._background.discard(task)
            if not self._intentional_close:
                self.disconnected.set()

    async def schedule_reconnect(
        self, connection, configuration, delay, close_old_connection=True
    ):
        # SDK创建的轮换任务也受适配器关闭管理。真正重连由唯一市场数据管理者执行。
        task = asyncio.current_task()
        self._background.add(task)
        try:
            await asyncio.sleep(delay)
            if not self._intentional_close:
                self.disconnected.set()
        finally:
            self._background.discard(task)

    async def command(self, method, streams=None):
        async with self._command_lock:
            connection = self._connection
            if connection is None or self.disconnected.is_set():
                raise ConnectionError("SDK行情连接不可用")
            request_id = uuid4().hex
            payload = {"method": method, "id": request_id}
            if streams is not None:
                payload["params"] = streams
            try:
                future = await super().send_message(payload, connection)
                response = await asyncio.wait_for(future, 3)
                if (
                    response.get("id") != request_id
                    or "result" not in response
                    or response.get("code") is not None
                ):
                    raise ValueError("WS控制请求失败")
                return response["result"]
            except BaseException:
                self.disconnected.set()
                raise
            finally:
                connection.pending_request.pop(request_id, None)

    async def subscribe_batch(self, symbols):
        streams = [f"{symbol.lower()}@kline_1d" for symbol in symbols]
        if streams:
            # 这些回调表是SDK连接对象的接收契约，封装在此SDK子类内；业务层不访问SDK状态。
            for stream in streams:
                self._connection.stream_callback_map[stream] = [self._on_kline]
                self._connection.response_types[stream] = None
            if await self.command("SUBSCRIBE", streams) is not None:
                raise ValueError("WS订阅回执无效")

    async def unsubscribe_batch(self, symbols):
        streams = [f"{symbol.lower()}@kline_1d" for symbol in symbols]
        if streams:
            if await self.command("UNSUBSCRIBE", streams) is not None:
                raise ValueError("WS退订回执无效")
            for stream in streams:
                self._connection.stream_callback_map.pop(stream, None)
                self._connection.response_types.pop(stream, None)

    async def finish(self):
        self._intentional_close = True
        await super().close_connection()
        # init_connection通过create_task创建SDK收包/轮换任务，让它们注册后统一回收。
        await asyncio.sleep(0)
        tasks = tuple(
            task for task in self._background if task is not asyncio.current_task()
        )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._background.clear()
        self._connection = None
