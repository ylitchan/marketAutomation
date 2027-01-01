"""订单回报、持仓核对和历史字段共用的正值口径。"""

import math


def positive_number(raw):
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except TypeError, ValueError, OverflowError:
        return None
    return value if 0 < value < math.inf else None


def positive_integer(raw):
    return raw if type(raw) is int and raw > 0 else None
