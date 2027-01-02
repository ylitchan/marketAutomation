"""PushPlus 客户端和异步消息投递。"""

import asyncio
import os
from functools import lru_cache
from typing import Literal

from perk_pushplus import Channel, PushPlusClient, PushPlusConfig, SendRequest, Template

from trading.notifications.formatter import TradeNotification

PushPlusDestination = Literal["pushplus", "feishu", "wecom"]
PushPlusMessage = TradeNotification | str

_WEBHOOK_OPTIONS = {
    "feishu": "PUSHPLUS_FEISHU_OPTION",
    "wecom": "PUSHPLUS_WECOM_OPTION",
}


@lru_cache(maxsize=4)
def _get_pushplus_client(token: str, secret_key: str) -> PushPlusClient:
    return PushPlusClient(PushPlusConfig(token=token, secret_key=secret_key or None))


def _build_pushplus_request(
    message: PushPlusMessage,
    destination: PushPlusDestination,
) -> SendRequest:
    if destination == "pushplus":
        request = SendRequest(channel=Channel.WECHAT, option=None)
    elif destination in _WEBHOOK_OPTIONS:
        option = os.getenv(_WEBHOOK_OPTIONS[destination], "").strip() or destination
        request = SendRequest(channel=Channel.WEBHOOK, option=option)
    else:
        raise ValueError(f"未知 PushPlus 发送目标: {destination}")
    if isinstance(message, TradeNotification):
        request.title = message.title
        request.content = message.content
        request.template = Template.MARKDOWN
    elif isinstance(message, str):
        request.content = message
        request.template = Template.TXT
        if destination != "pushplus":
            request.title = "交易信号"
    else:
        raise TypeError("PushPlus 消息必须是 TradeNotification 或文本")
    return request


def _send_pushplus_sync(
    message: PushPlusMessage,
    token: str,
    secret_key: str,
    destination: PushPlusDestination,
) -> None:
    client = _get_pushplus_client(token, secret_key)
    client.send(_build_pushplus_request(message, destination))


async def send_pushplus(
    message: PushPlusMessage,
    token: str | None = None,
    secret_key: str | None = None,
    *,
    channel: PushPlusDestination = "pushplus",
) -> bool:
    token = token or os.getenv("PUSHPLUS_TOKEN")
    if not token:
        return False
    if secret_key is None:
        secret_key = os.getenv("PUSHPLUS_SECRET_KEY", "")
    await asyncio.to_thread(_send_pushplus_sync, message, token, secret_key, channel)
    return True


class Notifications:
    def __init__(self, http, logger):
        self.http, self.logger = http, logger

    async def send(self, message, *, channel="pushplus"):
        content = message.content if isinstance(message, TradeNotification) else message
        self.logger.info(f"发送消息: {content}")
        try:
            sent = await asyncio.wait_for(
                send_pushplus(message, channel=channel), self.http.timeout
            )
            if not sent:
                self.logger.warning("未配置 PUSHPLUS_TOKEN")
        except Exception:
            self.logger.exception(f"{channel}消息发送失败")
