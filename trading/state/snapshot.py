"""快照和待确认原单共用的持仓编解码与文件原子替换。"""

import json
import logging
import os
import tempfile
from dataclasses import replace

from pydantic import ValidationError

from trading.domain.numbers import positive_number
from trading.domain.observation import Observation
from trading.domain.order import (
    ActionKind,
    FillReceipt,
    OrderSignal,
    PreparedOrder,
    TradeIntent,
)
from trading.domain.position import AsharePosition, OIStop, Position, VolumeStop
from trading.domain.state import VerifiedHolding
from trading.history.records import validated_trade


class SnapshotCodec:
    def __init__(self, market: str):
        self.market = market

    def _legacy_position_id(self, symbol, row):
        # 旧快照和旧待确认订单可能保存了同一仓的不同均价、轨道和次数。
        return f"legacy:{self.market}:{symbol}:{row['position_side']}:{row['date']}"

    def decode_position(self, symbol, row):
        data = row.copy()
        if self.market == "AUTOBN" and "position_id" not in data:
            data["position_id"] = self._legacy_position_id(symbol, data)
        threshold = data.pop("stop_guard_threshold", 0.0)
        data.pop("close_side", None)
        if self.market == "AUTOBN":
            data["guard"] = OIStop(open_interest=threshold)
            return Position.model_validate(data)
        if not data.get("position_id"):
            raise ValueError("模拟持仓缺少仓号")
        data["guard"] = VolumeStop(volume=threshold)
        return AsharePosition.model_validate(data)

    def decode_receipt(self, raw, order):
        try:
            receipt = FillReceipt.model_validate(raw)
            if (
                receipt.client_order_id == order.client_order_id
                and receipt.symbol == order.intent.symbol
                and receipt.position_id == order.intent.position.position_id
                and receipt.action == order.intent.kind.value
                and order.confirmed_trade is None
            ):
                return receipt
        except ValidationError:
            pass
        logging.getLogger(self.market).warning("成交回报缺失或与原单不符，按原单号补查")
        return None

    def decode_pending(self, row):
        raw = row.copy()
        intent = raw.pop("intent").copy()
        intent["kind"] = ActionKind(intent["kind"])
        position = intent["position"].copy()
        if "position_id" not in position:
            position["position_id"] = (
                raw["client_order_id"]
                if intent["kind"] == ActionKind.OPEN and raw.get("client_order_id")
                else self._legacy_position_id(intent["symbol"], position)
            )
        guard = position.pop("guard", None)
        if guard:
            position["guard"] = (
                OIStop.model_validate(guard)
                if "open_interest" in guard
                else VolumeStop.model_validate(guard)
            )
        intent["position"] = Position.model_validate(position)
        if intent.get("observation"):
            intent["observation"] = Observation.model_validate(intent["observation"])
        if raw.get("signal") is not None:
            try:
                raw["signal"] = OrderSignal.model_validate(raw["signal"])
            except ValidationError:
                logging.getLogger(self.market).warning(
                    "原订单信号数据无效，仅恢复订单本身"
                )
                raw["signal"] = None
        raw["quantity_step"] = positive_number(raw.get("quantity_step"))
        raw["close_account_entry"] = positive_number(raw.get("close_account_entry"))
        raw["position_ended"] = raw.get("position_ended") is True
        if raw.get("confirmed_trade") is not None:
            trade = validated_trade(raw["confirmed_trade"])
            raw["confirmed_trade"] = (
                trade
                if trade and trade["execution_id"] == raw.get("client_order_id")
                else None
            )
        receipt = raw.pop("receipt", None)
        if raw.get("verified_holding") is not None:
            raw["verified_holding"] = VerifiedHolding.model_validate(
                raw["verified_holding"]
            )
        order = PreparedOrder(TradeIntent(**intent), **raw)
        if receipt is not None:
            order = replace(order, receipt=self.decode_receipt(receipt, order))
        return order

    @staticmethod
    def encode_position(position):
        row = position.model_dump(mode="json", exclude={"guard"})
        row["close_side"] = position.close_side.value
        guard = position.guard
        row["stop_guard_threshold"] = (
            guard.open_interest
            if isinstance(guard, OIStop)
            else guard.volume
            if isinstance(guard, VolumeStop)
            else 0.0
        )
        return row

    @staticmethod
    def encode_order(order):
        row = vars(order).copy()
        if order.signal:
            row["signal"] = order.signal.model_dump(mode="json", exclude_unset=True)
        if order.receipt is None:
            del row["receipt"]
        else:
            row["receipt"] = order.receipt.model_dump(mode="json")
        if order.close_account_entry is None:
            del row["close_account_entry"]
        if order.verified_holding is None:
            del row["verified_holding"]
        else:
            row["verified_holding"] = order.verified_holding.model_dump()
        if order.confirmed_trade is None:
            del row["confirmed_trade"]
        if not order.position_ended:
            del row["position_ended"]
        intent = vars(order.intent).copy()
        intent["kind"] = order.intent.kind.value
        intent["position"] = order.intent.position.model_dump(mode="json")
        intent["observation"] = (
            order.intent.observation.model_dump(mode="json")
            if order.intent.observation
            else None
        )
        row["intent"] = intent
        return row


def read_snapshot(filename):
    with open(filename, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or any(
        not isinstance(data.get(k, {}), dict) for k in ("POSITIONS", "OBSERVATIONS")
    ):
        raise ValueError("状态文件格式错误")
    return data


def replace_snapshot(filename, data):
    payload = json.dumps(data, ensure_ascii=False, indent=4)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(filename),
            prefix=os.path.basename(filename) + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, filename)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.remove(temporary_name)
