"""交易日和原单信号统一使用上海时区。"""

import datetime
from zoneinfo import ZoneInfo

MARKET_TIMEZONE = ZoneInfo("Asia/Shanghai")


def market_time(now=None):
    if now is None:
        return datetime.datetime.now(MARKET_TIMEZONE)
    return (
        now.replace(tzinfo=MARKET_TIMEZONE)
        if now.tzinfo is None
        else now.astimezone(MARKET_TIMEZONE)
    )
