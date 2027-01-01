"""PushPlus 客户端和异步消息投递。"""

import asyncio
import os
from functools import lru_cache
from typing import Literal

from perk_pushplus import Channel, PushPlusClient, SendRequest, Template

from trading.notifications.formatter import TradeNotification

PushPlusDestination = Literal["pushplus", "feishu", "wecom"]

_WEBHOOK_OPTIONS = {
    "feishu": ("PUSHPLUS_FEISHU_OPTION", "feishu"),
    "wecom": ("PUSHPLUS_WECOM_OPTION", "wecom"),
}

PushPlusMessage = TradeNotification | str


@lru_cache(maxsize=4)
def _get_pushplus_client(token: str, secret_key: str) -> PushPlusClient:
    builder = PushPlusClient.builder().token(token)
    if secret_key:
        builder = builder.secret_key(secret_key)
    return builder.build()


def _resolve_pushplus_destination(
    destination: PushPlusDestination,
) -> tuple[Channel, str | None]:
    if destination == "pushplus":
        return Channel.WECHAT, None
    try:
        env_name, default_option = _WEBHOOK_OPTIONS[destination]
    except KeyError as exc:
        raise ValueError(f"未知 PushPlus 发送目标: {destination}") from exc
    return Channel.WEBHOOK, os.getenv(env_name, "").strip() or default_option


def _build_pushplus_request(
    message: PushPlusMessage,
    destination: PushPlusDestination,
) -> SendRequest:
    channel, option = _resolve_pushplus_destination(destination)
    builder = SendRequest.builder().channel(channel)
    if option:
        builder = builder.option(option)
    if isinstance(message, TradeNotification):
        builder = (
            builder.title(message.title)
            .content(message.content)
            .template(Template.MARKDOWN)
        )
    elif isinstance(message, str):
        builder = builder.content(message).template(Template.TXT)
        if channel == Channel.WEBHOOK:
            builder = builder.title("交易信号")
    else:
        raise TypeError("PushPlus 消息必须是 TradeNotification 或文本")
    return builder.build()


def _send_pushplus_sync(
    message: PushPlusMessage,
    token: str,
    secret_key: str,
    destination: PushPlusDestination,
) -> None:
    _get_pushplus_client(token, secret_key).send(
        _build_pushplus_request(message, destination)
    )


async def send_pushplus(
    message: PushPlusMessage,
    token: str | None = None,
    secret_key: str | None = None,
    *,
    channel: PushPlusDestination = "pushplus",
) -> bool:
    target_token = token or os.getenv("PUSHPLUS_TOKEN")
    if not target_token:
        return False

    target_secret_key = secret_key
    if target_secret_key is None:
        target_secret_key = os.getenv("PUSHPLUS_SECRET_KEY", "")
    await asyncio.to_thread(
        _send_pushplus_sync,
        message,
        target_token,
        target_secret_key,
        channel,
    )
    return True


class Notifications:
    def __init__(self, http, logger):
        self.http, self.logger = http, logger

    async def send(self, message, *, channel="pushplus"):
        self.logger.info(
            f"发送消息: {message.content if isinstance(message, TradeNotification) else message}"
        )
        try:
            sent = await asyncio.wait_for(
                send_pushplus(message, channel=channel), self.http.timeout
            )
            if not sent:
                self.logger.warning("未配置 PUSHPLUS_TOKEN")
        except Exception:
            self.logger.exception(f"{channel}消息发送失败")
