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
from trading.domain.state import StatePatch, VerifiedHolding
from trading.history.records import validated_trade


def dump_observation(obs):
    return obs.model_dump(mode="json") if obs else None


def read_observation(row):
    return Observation.model_validate(row) if row is not None else None


class SnapshotCodec:
    def __init__(self, market: str):
        self.market = market

    def _legacy_position_id(self, symbol, row):
        # 旧快照和旧待确认订单可能保存了同一仓的不同均价、轨道和次数。
        return f"legacy:{self.market}:{symbol}:{row['position_side']}:{row['date']}"

    def decode_position(self, symbol, row):
        data = row.copy()
        threshold = data.pop("stop_guard_threshold", 0.0)
        data.pop("close_side", None)
        if self.market == "AUTOBN":
            if "position_id" not in data:
                data["position_id"] = self._legacy_position_id(symbol, data)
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
            if intent["kind"] == ActionKind.OPEN and raw.get("client_order_id"):
                position["position_id"] = raw["client_order_id"]
            else:
                position["position_id"] = self._legacy_position_id(
                    intent["symbol"], position
                )
        if guard := position.pop("guard", None):
            guard_type = OIStop if "open_interest" in guard else VolumeStop
            position["guard"] = guard_type.model_validate(guard)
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
        for field in ("quantity_step", "close_account_entry"):
            raw[field] = positive_number(raw.get(field))
        raw["position_ended"] = raw.get("position_ended") is True
        if raw.get("confirmed_trade") is not None:
            trade = validated_trade(raw["confirmed_trade"])
            matches = trade and trade["execution_id"] == raw.get("client_order_id")
            raw["confirmed_trade"] = trade if matches else None
        receipt = raw.pop("receipt", None)
        if (held := raw.get("verified_holding")) is not None:
            raw["verified_holding"] = VerifiedHolding.model_validate(held)
        order = PreparedOrder(TradeIntent(**intent), **raw)
        if receipt is not None:
            order = replace(order, receipt=self.decode_receipt(receipt, order))
        return order

    @staticmethod
    def encode_position(position):
        row = position.model_dump(mode="json", exclude={"guard"})
        row["close_side"] = position.close_side.value
        guard = position.guard
        if isinstance(guard, OIStop):
            threshold = guard.open_interest
        elif isinstance(guard, VolumeStop):
            threshold = guard.volume
        else:
            threshold = 0.0
        row["stop_guard_threshold"] = threshold
        return row

    def encode_account(self, patch: StatePatch):
        return {
            "type": "account",
            "symbols": patch.confirmed_flat,
            "verified_held": {k: v.model_dump() for k, v in patch.verified_held},
            "positions": {
                k: self.encode_position(v) if v else None for k, v in patch.positions
            },
            "observations": {k: dump_observation(v) for k, v in patch.observations},
        }

    def decode_account(self, event) -> StatePatch:
        return StatePatch(
            positions=tuple(
                (k, self.decode_position(k, v) if v else None)
                for k, v in event.get("positions", {}).items()
            ),
            observations=tuple(
                (k, Observation.model_validate(v) if v else None)
                for k, v in event["observations"].items()
            ),
            confirmed_flat=tuple(event["symbols"]),
            verified_held=tuple(
                (k, VerifiedHolding.model_validate(v))
                for k, v in event.get("verified_held", {}).items()
            ),
        )

    @staticmethod
    def encode_order(order):
        row = vars(order).copy()
        if order.signal:
            row["signal"] = order.signal.model_dump(mode="json", exclude_unset=True)
        for field, mode in (("receipt", "json"), ("verified_holding", "python")):
            if row[field] is None:
                del row[field]
            else:
                row[field] = row[field].model_dump(mode=mode)
        for field in ("confirmed_trade", "close_account_entry"):
            if row[field] is None:
                del row[field]
        if not order.position_ended:
            del row["position_ended"]
        intent = order.intent
        row["intent"] = {
            **vars(intent),
            "kind": intent.kind.value,
            "position": intent.position.model_dump(mode="json"),
            "observation": dump_observation(intent.observation),
        }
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
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=os.path.dirname(filename),
        prefix=os.path.basename(filename) + ".",
        suffix=".tmp",
        delete_on_close=False,
    ) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        os.replace(stream.name, filename)
