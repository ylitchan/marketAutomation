import logging
import os
from dataclasses import replace
from types import MappingProxyType

from pydantic import ValidationError

from trading.clock import market_time
from trading.domain.observation import Observation
from trading.domain.order import ActionKind, FillReceipt
from trading.domain.position import (
    AsharePosition,
    PendingHolding,
    Position,
    PositionSide,
    StrategyTag,
)
from trading.domain.state import StatePatch, StateSnapshot, VerifiedHolding
from trading.history.records import record_position, validated_trade
from trading.history.writer import TradeHistory
from trading.state.journal import OrderJournal
from trading.state.simulation import (
    check_stock_fill,
    check_stock_observation,
    check_stock_snapshot,
)
from trading.state.snapshot import (
    SnapshotCodec,
    dump_observation,
    read_observation,
    read_snapshot,
    replace_snapshot,
)


def _recovery_row(symbol, side, position_id):
    return {"symbol": symbol, "side": side, "position_id": position_id}


def _settlement_patch(symbol, position, observation):
    return StatePatch(
        positions=((symbol, position),), observations=((symbol, observation),)
    )


def _set_or_remove(rows, symbol, value):
    if value is None:
        rows.pop(symbol, None)
    else:
        rows[symbol] = value


class TradingState:
    """每个市场唯一的状态写入者，统一处理在线结算和中断重放。"""

    def __init__(self, market, filename):
        self.market = market
        self._logger = logging.getLogger(market)
        self.filename = os.path.abspath(os.fspath(filename))
        self.history = TradeHistory(market, self.filename)
        self._loaded = False
        self._positions = {}
        self._position_type = AsharePosition if market == "AUTOA" else Position
        self._observations = {}
        self._extras = {}
        self._pending = {}
        self._pending_holdings: dict[str, PendingHolding] = {}
        self._recovery_ids = {}
        self._unsaved_symbols = set()
        self._changed_positions: set[str] = set()
        self._codec = SnapshotCodec(market)
        self.journal = OrderJournal(market, self.filename)

    def snapshot(self):
        pending_sides = {}
        for symbol, order in self._pending.items():
            if order.position_ended:
                continue
            active = self._positions.get(symbol)
            intended = order.intent.position
            if active is None or active.position_id == intended.position_id:
                pending_sides[symbol] = intended.position_side
        return StateSnapshot(
            MappingProxyType(self._positions.copy()),
            MappingProxyType(self._observations.copy()),
            MappingProxyType(self._recovery_ids.copy()),
            MappingProxyType(pending_sides),
            MappingProxyType(self._pending_holdings.copy()),
        )

    def apply(self, patch: StatePatch):
        # 先检查完整补丁，避免错误类型产生半份状态。
        for updates, expected in (
            (patch.positions, self._position_type),
            (patch.observations, Observation),
        ):
            for _, value in updates:
                if value is not None and not isinstance(value, expected):
                    raise TypeError("状态变更类型错误")
        verified = patch.confirmed_flat or patch.verified_held
        if verified:
            try:
                self._append_order_event(self._codec.encode_account(patch))
            except OSError, ValueError, TypeError, OverflowError:
                self._unsaved_symbols.update(symbol for symbol, _ in patch.positions)
                self._unsaved_symbols.update(patch.confirmed_flat)
                self._unsaved_symbols.update(k for k, _ in patch.verified_held)
                self._logger.exception("核仓事件写入失败，改存快照")
        else:
            for symbol, held in patch.positions:
                previous = self._positions.get(symbol)
                if previous is not None and held is not None and held != previous:
                    self._changed_positions.add(symbol)
        self._apply_patch(patch)
        if verified:
            self.retry_snapshot()

    def _apply_patch(self, patch):
        for symbol, held in patch.positions:
            if held is None:
                self._positions.pop(symbol, None)
                continue
            key = symbol, held.position_side
            if self._recovery_ids and self._recovery_ids.get(key) != held.position_id:
                self._forget_recovery(symbol)
            waiting = self._pending_holdings.get(symbol)
            if waiting is not None and waiting.position.position_id != held.position_id:
                self._pending_holdings.pop(symbol)
            self._positions[symbol] = held
        for symbol, obs in patch.observations:
            _set_or_remove(self._observations, symbol, obs)
        for symbol, evidence in patch.verified_held:
            self._verify_holding(symbol, evidence)
            self._pending_holdings.pop(symbol, None)
        for symbol in patch.confirmed_flat:
            self._clear_position(symbol)

    def _verify_holding(self, symbol, evidence):
        order = self._pending.get(symbol)
        if order is None or order.position_ended:
            return
        intent = order.intent
        if not (
            order.receipt or order.confirmed_trade or intent.kind == ActionKind.OPEN
        ):
            return
        previous = order.verified_holding
        if previous is not None and evidence.entry_price is None:
            if evidence.quantity == previous.quantity:
                evidence = previous
            elif previous.size_changed(evidence.quantity):
                held = self._positions.get(symbol)
                if held is not None and held.position_id == intent.position.position_id:
                    self._positions[symbol] = held.awaiting_cost()
        self._pending[symbol] = replace(order, verified_holding=evidence)

    def save_position_changes(self):
        if self._changed_positions:
            self._unsaved_symbols.update(self._changed_positions)
            self._changed_positions.clear()
            self.retry_snapshot()

    def retry_snapshot(self):
        if self._unsaved_symbols:
            try:
                self.save()
            except OSError, ValueError, TypeError, OverflowError:
                self._logger.exception(
                    "交易状态未保存，暂停相关标的开仓和加仓，下轮重试"
                )

    def position(self, symbol) -> Position | None:
        return self._positions.get(symbol)

    def pending_holding(self, symbol):
        return self._pending_holdings.get(symbol)

    def can_increase(self, symbol):
        held = self._positions.get(symbol)
        return (
            symbol not in self._unsaved_symbols
            and symbol not in self._pending_holdings
            and (held is None or held.pending_cost is None)
        )

    def _clear_position(self, symbol):
        self._changed_positions.discard(symbol)
        self._positions.pop(symbol, None)
        self._pending_holdings.pop(symbol, None)
        self._forget_recovery(symbol)
        self.history.forget_position(symbol)
        pending = self._pending.get(symbol)
        if pending is not None and not pending.position_ended:
            self._pending[symbol] = replace(pending, position_ended=True)

    def remember_recovery(self, symbol, position: Position):
        side, position_id = position.position_side, position.position_id
        if self._recovery_ids.get((symbol, side)) == position_id:
            return
        self._forget_recovery(symbol)
        self._recovery_ids[symbol, side] = position_id
        try:
            row = _recovery_row(symbol, side, position_id)
            self._append_order_event({"type": "recovered", **row})
        except Exception:
            self._logger.exception("恢复仓号未落盘，继续持仓管理")

    def _forget_recovery(self, symbol):
        for side in PositionSide:
            self._recovery_ids.pop((symbol, side), None)

    def _restore_recovery(self, event):
        try:
            symbol = event["symbol"]
            position_id = event["position_id"]
            if position_id is None:
                self._forget_recovery(symbol)
                return
            side = PositionSide(event["side"])
            if not isinstance(position_id, str) or not position_id:
                raise ValueError("恢复仓号无效")
            current = self._positions.get(symbol)
            if current is None or (current.position_side, current.position_id) == (
                side,
                position_id,
            ):
                self._forget_recovery(symbol)
                self._recovery_ids[symbol, side] = position_id
        except KeyError, TypeError, ValueError:
            self._logger.exception("跳过无效恢复仓号")

    def pending_order(self, symbol):
        return self._pending.get(symbol)

    def pending_symbols(self):
        return tuple(self._pending)

    def remember_order(self, order, *, durable=False):
        symbol = order.intent.symbol
        if durable:
            self._append_order_event(
                {
                    "type": "pending",
                    "order": self._codec.encode_order(order),
                    "observation": dump_observation(self._observations.get(symbol)),
                }
            )
        self._pending[symbol] = order

    def _restore_submit_state(self, order, event):
        intent = order.intent
        symbol = intent.symbol
        active = self._positions.get(symbol)
        if active is not None:
            if active.position_id != intent.position.position_id:
                return
            # 发单时的轨道和 OI 保护可能比上一次正式快照更新，订单本身不能证明有仓。
            self._positions[symbol] = intent.position.model_copy(
                update={"close_reason": active.close_reason}
            )
        if "observation" in event:
            obs = read_observation(event["observation"])
            _set_or_remove(self._observations, symbol, obs)

    def _order_state(self, symbol, position, observation, clear_position):
        state = {"symbol": symbol}
        if waiting := self._pending_holdings.get(symbol):
            state["pending_holding"] = waiting.model_dump(mode="json")
        state["position"] = self._codec.encode_position(position) if position else None
        state["observation"] = dump_observation(observation)
        state["clear_position"] = clear_position
        return state

    def _write_resolution(self, symbol, position, observation, clear_position, trade):
        state = self._order_state(symbol, position, observation, clear_position)
        event = {"type": "resolved", **state}
        if trade is not None:
            event["trade"] = trade
        self._append_order_event(event)

    def _restore_order_state(self, event):
        symbol = event["symbol"]
        raw = event["position"]
        position = self._codec.decode_position(symbol, raw) if raw is not None else None
        observation = read_observation(event["observation"])
        if self.market == "AUTOA":
            self._check_simulation(
                event.get("trade"),
                symbol,
                position,
                observation,
                event["clear_position"],
            )
        self._apply_patch(_settlement_patch(symbol, position, observation))
        if event.get("clear_position") is True:
            self._clear_position(symbol)
        elif "pending_holding" in event:
            self._pending_holdings[symbol] = PendingHolding.model_validate(
                event["pending_holding"]
            )
        else:
            self._pending_holdings.pop(symbol, None)

    def record_receipt(self, order, result, confirmed_time):
        try:
            receipt = FillReceipt(
                client_order_id=order.client_order_id,
                symbol=order.intent.symbol,
                position_id=order.intent.position.position_id,
                action=order.intent.kind.value,
                confirmed_time=confirmed_time,
                executed_quantity=result.executed_quantity,
                fill_price=result.fill_price,
                exchange_order_id=result.exchange_order_id,
                exchange_update_ms=result.exchange_update_ms,
            )
        except ValidationError:
            self._logger.exception("首次成交回报字段异常，继续核实余仓并保存结算")
            return
        self._retain_confirmation(replace(order, receipt=receipt))

    def _retain_confirmation(self, order, *, clear_position=False):
        symbol = order.intent.symbol
        self._pending[symbol] = order
        receipt = order.receipt
        try:
            if receipt is not None:
                event = {
                    "type": "receipt",
                    "symbol": symbol,
                    "receipt": receipt.model_dump(mode="json"),
                }
            else:
                event = {"type": "pending", "order": self._codec.encode_order(order)}
                position = self._positions.get(symbol)
                observation = self._observations.get(symbol)
                event.update(
                    self._order_state(symbol, position, observation, clear_position)
                )
            self._append_order_event(event)
        except Exception:
            self._logger.exception(
                "首次成交回报写入失败，改存快照后核实余仓"
                if receipt is not None
                else "备用记录写入失败，改存已确认成交快照"
            )
            self._unsaved_symbols.add(symbol)
            self.retry_snapshot()

    def _check_simulation(self, trade, symbol, position, observation, clear_position):
        fill = check_stock_fill(trade, self.history.unwritten)
        previous = self._positions.get(symbol)
        if (
            fill.symbol != symbol
            or (position is None) is not clear_position
            or clear_position != (fill.remaining_quantity == 0)
            or (fill.action == "OPEN") != (previous is None)
            or any(
                held.position_id != fill.position_id or held.name != fill.name
                for held in (position, previous)
                if held is not None
            )
            or (previous is not None and not fill.before.matches(previous))
        ):
            raise ValueError("模拟成交与持仓状态不一致，保留原始文件")
        if position is not None:
            if any(trade.get(k) != v for k, v in record_position(position).items()):
                raise ValueError("模拟成交与持仓状态不一致，保留原始文件")
            check_stock_observation(position, observation)
        prior = self._observations.get(symbol)
        if (
            fill.close_status == "partial"
            and prior is not None
            and (
                observation is None
                or not set(prior.strategy).issubset(observation.strategy)
                or observation.earliest_open_timestamp != prior.earliest_open_timestamp
                or observation.reopen_pending_date != prior.reopen_pending_date
            )
        ):
            raise ValueError("模拟部分卖出不能清除观察标记或改变冷却")
        if clear_position and (
            observation is None
            or observation.reopen_pending_date
            != market_time(fill.signal_time).date().isoformat()
            or observation.earliest_open_timestamp is not None
            or StrategyTag.N in observation.strategy
        ):
            raise ValueError("模拟全平缺少对应交易日的观察冷却，保留原始文件")

    def commit_fill(
        self,
        symbol,
        position,
        observation,
        trade,
        *,
        durable,
        clear_position,
        pending_holding,
        verified_holding: VerifiedHolding | None,
    ):
        if self.market == "AUTOA":
            self._check_simulation(trade, symbol, position, observation, clear_position)
            self._write_resolution(symbol, position, observation, clear_position, trade)
        if verified_holding is not None:
            # 解除写入失败时，重试比较最近一次核实的仓量，不从首次成交流水倒推。
            self._pending[symbol] = replace(
                self._pending[symbol], verified_holding=verified_holding
            )
        _set_or_remove(self._pending_holdings, symbol, pending_holding)
        self.apply(_settlement_patch(symbol, position, observation))
        self.resolve_order(
            symbol, durable=durable, clear_position=clear_position, trade=trade
        )

    def resolve_order(
        self, symbol, *, durable=False, clear_position=False, trade=None, unfilled=False
    ):
        pending = self._pending.get(symbol)
        if pending is not None and pending.confirmed_trade is not None:
            trade = pending.confirmed_trade
        if trade is not None:
            trade = self._enqueue_trade(trade)
        if durable:
            position = None if clear_position else self._positions.get(symbol)
            observation = self._observations.get(symbol)
            try:
                self._write_resolution(
                    symbol, position, observation, clear_position, trade
                )
            except Exception:
                if (
                    unfilled
                    and pending
                    and not (pending.receipt or pending.confirmed_trade)
                ):
                    self._logger.exception("零成交解除事件写入失败，改存保仓快照")
                    self._pending.pop(symbol)
                    self._unsaved_symbols.add(symbol)
                    self.retry_snapshot()
                    return
                if trade is not None and pending is not None:
                    if clear_position:
                        self._clear_position(symbol)
                    confirmed = replace(
                        self._pending[symbol], receipt=None, confirmed_trade=trade
                    )
                    self._retain_confirmation(confirmed, clear_position=clear_position)
                raise
        if clear_position:
            self._clear_position(symbol)
        # 已同步的解除事件包含结算后的保护，不能再保存成交前的补丁。
        if durable or self.market == "AUTOA":
            self._changed_positions.discard(symbol)
        self._pending.pop(symbol, None)

    def _enqueue_trade(self, trade):
        try:
            return self.history.enqueue_trade(trade)
        except Exception:
            self._logger.exception("成交日志入队失败，保留至快照")
            if (trade := validated_trade(trade)) is not None:
                return self.history.unwritten.setdefault(trade["execution_id"], trade)
            return None

    def _append_order_event(self, event):
        if not self._loaded:
            raise RuntimeError("状态未加载，禁止提交真实订单")
        self.journal.append(event)

    def _replay_event(self, event):
        kind = event["type"]
        if self.market == "AUTOA" and (
            kind != "resolved" or "pending_holding" in event
        ):
            raise ValueError("模拟恢复日志只能包含成交事件")
        if kind == "pending":
            order = self._codec.decode_pending(event["order"])
            if "position" in event:
                self._restore_order_state(event)
            else:
                self._restore_submit_state(order, event)
            self.remember_order(order)
        elif kind == "receipt":
            symbol = event["symbol"]
            order = self._pending.get(symbol)
            if order is not None:
                receipt = self._codec.decode_receipt(event.get("receipt"), order)
                if receipt is not None:
                    self._pending[symbol] = replace(order, receipt=receipt)
        elif kind == "recovered":
            self._restore_recovery(event)
        elif kind in ("flat", "account"):
            self._apply_patch(self._codec.decode_account(event))
        elif kind == "resolved":
            self._restore_order_state(event)
            self.resolve_order(event["symbol"], trade=event.get("trade"))
        else:
            raise ValueError("订单日志事件无效")

    def load(self):
        self._loaded = False
        data = read_snapshot(self.filename)
        positions = {
            k: self._codec.decode_position(k, v)
            for k, v in data.pop("POSITIONS", {}).items()
        }
        observations = {
            k: Observation.model_validate(v)
            for k, v in data.pop("OBSERVATIONS", {}).items()
        }
        raw_pending = data.pop("PENDING_ORDERS", {})
        raw_holdings = data.pop("PENDING_HOLDINGS", {})
        if not isinstance(raw_pending, dict):
            raise ValueError("状态文件待确认订单格式错误")
        if self.market == "AUTOA" and (raw_pending or raw_holdings):
            raise ValueError("模拟市场不应有待确认订单或待核实持仓")
        self._pending = {
            k: self._codec.decode_pending(v) for k, v in raw_pending.items()
        }
        self._positions, self._observations = positions, observations
        self._pending_holdings = {
            k: PendingHolding.model_validate(v) for k, v in raw_holdings.items()
        }
        recovery_ids = data.pop("RECOVERY_IDS", [])
        unwritten = data.pop("UNWRITTEN_TRADES", [])
        sequence = data.pop("ORDER_JOURNAL_SEQUENCE", 0)
        self._extras = data
        self._unsaved_symbols.clear()
        self._changed_positions.clear()
        self._recovery_ids.clear()
        if isinstance(recovery_ids, list):
            for row in recovery_ids:
                self._restore_recovery(row)
        if isinstance(unwritten, list):
            if self.market == "AUTOA":
                check_stock_snapshot(positions, observations, unwritten)
            for row in unwritten:
                self._enqueue_trade(row)
        elif self.market == "AUTOA":
            raise ValueError("模拟市场待归档成交格式错误")
        else:
            logging.getLogger(__name__).error("待归档成交格式错误，继续恢复订单和持仓")
        self.journal.replay(int(sequence), self._replay_event)
        for order in self._pending.values():
            if order.confirmed_trade:
                self._enqueue_trade(order.confirmed_trade)
        self._loaded = True

    def serialize(self):
        data = {
            **self._extras,
            "POSITIONS": {
                k: self._codec.encode_position(v) for k, v in self._positions.items()
            },
            "OBSERVATIONS": {
                k: v.model_dump(mode="json") for k, v in self._observations.items()
            },
        }
        orphan_ids = [
            _recovery_row(symbol, side, position_id)
            for (symbol, side), position_id in self._recovery_ids.items()
            if symbol not in self._positions
        ]
        if orphan_ids:
            data["RECOVERY_IDS"] = orphan_ids
        if self._pending_holdings:
            data["PENDING_HOLDINGS"] = {
                k: v.model_dump(mode="json") for k, v in self._pending_holdings.items()
            }
        if self.history.unwritten:
            data["UNWRITTEN_TRADES"] = list(self.history.unwritten.values())
        if self.journal.sequence:
            data["ORDER_JOURNAL_SEQUENCE"] = self.journal.sequence
        if self._pending:
            data["PENDING_ORDERS"] = {
                k: self._codec.encode_order(v) for k, v in self._pending.items()
            }
        return data

    def save(self):
        if not self._loaded:
            return
        replace_snapshot(self.filename, self.serialize())
        self._unsaved_symbols.clear()
        self._changed_positions.clear()
        self.journal.compact()
