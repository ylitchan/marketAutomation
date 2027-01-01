import asyncio
import math
from dataclasses import replace
from decimal import ROUND_DOWN, Decimal, InvalidOperation

from binance_common.errors import (
    BadRequestError,
    Error,
    ForbiddenError,
    RateLimitBanError,
    RequiredError,
    TooManyRequestsError,
    UnauthorizedError,
)

from trading.domain.market import OIReading
from trading.domain.numbers import positive_integer, positive_number
from trading.domain.order import (
    ActionKind,
    ExecutionResult,
    ExecutionStatus,
    PreparedOrder,
)
from trading.domain.position import PositionSide, StrategyTag
from trading.domain.state import VerifiedHolding
from trading.markets.base import TradeExecutor
from trading.markets.binance.gateway import (
    ClockRejection,
    DispatchExpired,
    OrderDispatch,
)
from trading.markets.binance.records import error_code, verified_holding
from trading.strategy.autobn.management import profit_stage
from trading.strategy.protection import (
    crosses_add_threshold,
    oi_stop_enabled,
    price_stop_hit,
)


class BinanceExecutor(TradeExecutor):
    REQUIRES_ORDER_JOURNAL = True
    DEFINITE_REJECTION_CODES = frozenset(
        {
            -1013,
            -1015,
            -1021,
            -1022,
            -2010,
            -2014,
            -2015,
            -2018,
            -2019,
            -2020,
            -2021,
            -2022,
            -2024,
            -2025,
            -2026,
            -2027,
            -2028,
        }
    )
    RISK_PER_TRADE = 0.1
    TARGET_PROFIT_RATIO = 0.1
    MAX_POSITION_RATIO = 0.1
    MAINTENANCE_MARGIN_RATE = 0.004
    MIN_NOTIONAL = 10

    def __init__(self, gateway, market_data, logger, *, leverage=5, health4open=70):
        self.gateway, self.market_data, self.logger = gateway, market_data, logger
        self.leverage, self.health4open = leverage, health4open
        self._missing_orders: dict[str, str] = {}

    def close_quantity(self, symbol, amount, ratio, precision):
        if precision is None:
            if ratio == 1:
                return amount
            self.logger.warning(f"{symbol} 缺少精度，暂缓部分平仓")
            return None
        return float(
            Decimal(str(amount * ratio)).quantize(precision, rounding=ROUND_DOWN)
        )

    def _close_ratio(self, amount, ratio, price):
        return 1 if amount * ratio * price < self.MIN_NOTIONAL else ratio

    async def prepare(self, intent, *, on_holding=None, expected_holding=None):
        try:
            if intent.kind == ActionKind.CLOSE:
                amount_price = await self.gateway.position_amount(
                    intent.symbol, intent.position.position_side.value
                )
                if amount_price is None:
                    self.logger.warning(f"{intent.symbol}查询持仓数量失败")
                    return None
                amount, entry = amount_price
                if not amount:
                    return PreparedOrder(
                        intent, 0, intent.price, entry, no_position=True
                    )
                evidence = VerifiedHolding(
                    quantity=amount, entry_price=positive_number(entry)
                )
                if expected_holding is not None and evidence != expected_holding:
                    return None
                if on_holding is not None:
                    on_holding(evidence)
                ratio = self._close_ratio(amount, intent.ratio, intent.price)
                precision = self.market_data.precision(intent.symbol)
                quantity = self.close_quantity(intent.symbol, amount, ratio, precision)
                if quantity is None or quantity <= 0:
                    return None
                return PreparedOrder(
                    intent,
                    quantity,
                    intent.price,
                    entry if entry > 0 else intent.position.entry_price,
                    ratio,
                    close_account_entry=positive_number(entry)
                    if intent.position.pending_cost
                    else None,
                    quantity_step=float(precision) if precision is not None else None,
                )
            position = intent.position
            if intent.kind == ActionKind.ADD and (
                position.pending_cost is not None
                or positive_number(intent.atr) is None
                or positive_number(intent.price) is None
            ):
                return None
            precision = self.market_data.precision(intent.symbol)
            if (
                precision is None
                or not 0 < position.stop_loss < math.inf
                or not 0 < position.take_profit < math.inf
            ):
                return None
            rows = await self.gateway.positions()
            symbol_positions = [p for p in rows if p.get("symbol") == intent.symbol]
            if intent.kind == ActionKind.OPEN and symbol_positions:
                self.market_data.require_position_recovery(intent.symbol)
                self.logger.error(
                    f"{intent.symbol} 账户已有持仓但本地无对应策略记录，拒绝重复开仓；需要恢复策略状态"
                )
                return None
            if len(symbol_positions) > 1:
                self.market_data.require_position_recovery(intent.symbol)
                self.logger.warning(
                    f"{intent.symbol} 存在双向仓位，取消加仓并等待账户核对"
                )
                return None
            if intent.kind == ActionKind.ADD:
                if (
                    not symbol_positions
                    or symbol_positions[0]["positionSide"]
                    != position.position_side.value
                ):
                    if symbol_positions:
                        self.market_data.require_position_recovery(intent.symbol)
                    self.logger.warning(
                        f"{intent.symbol} 已确认对应方向无持仓，取消加仓并清理本地旧记录"
                    )
                    return PreparedOrder(
                        intent, 0, intent.price, position.entry_price, no_position=True
                    )
                entry = positive_number(symbol_positions[0].get("entryPrice"))
                if entry is None or not crosses_add_threshold(
                    position.position_side, intent.price, entry, intent.atr
                ):
                    self.logger.warning(
                        f"{intent.symbol} 最新账户均价无效或不满足加仓条件，取消加仓"
                    )
                    return None
                evidence = verified_holding(symbol_positions[0])
                if expected_holding is not None and evidence != expected_holding:
                    return None
                if on_holding is not None:
                    on_holding(evidence)
            account, mark = await asyncio.gather(
                self.gateway.account(),
                self.gateway.call(
                    self.gateway.market_client.rest_api.mark_price, symbol=intent.symbol
                ),
            )
            if account["available"] <= 0 or not mark:
                return None
            raw_price = mark["markPrice"]
            if isinstance(raw_price, bool):
                return None
            price = float(raw_price)
            direction = 1 if position.position_side == PositionSide.LONG else -1
            sl_gap = direction * (price - position.stop_loss)
            tp_gap = direction * (position.take_profit - price)
            if not (sl_gap > 0 and tp_gap > 0):
                self.logger.warning(
                    f"{intent.symbol}标记价不在止损与止盈之间，取消本次开仓或加仓"
                )
                return None
            amount_raw = (
                account["equity"] * self.RISK_PER_TRADE / sl_gap
                + account["equity"] * self.TARGET_PROFIT_RATIO / tp_gap
            ) / 2
            max_amount = account["available"] * self.MAX_POSITION_RATIO / price
            if amount_raw > max_amount:
                amount_raw = max_amount
            quantity = float(
                Decimal(str(amount_raw)).quantize(precision, rounding=ROUND_DOWN)
            )
            notional = quantity * price
            if (
                notional < self.MIN_NOTIONAL
                or notional / self.leverage > account["available"]
            ):
                return None
            maintenance = sum(
                float(
                    p.get("maintMargin", 0)
                    or abs(float(p.get("notional", 0) or 0))
                    * self.MAINTENANCE_MARGIN_RATE
                )
                for p in rows
            )
            if not account["maintenance"]:
                maintenance += notional * self.MAINTENANCE_MARGIN_RATE
            equity = account["equity"]
            health = (
                100
                if maintenance == 0 and equity >= 0
                else 0
                if equity <= 0
                else round(min(100, max(0, (1 - maintenance / equity) * 100)))
            )
            if health < self.health4open:
                return None
            leverage = await self.gateway.change_leverage(intent.symbol, self.leverage)
            return PreparedOrder(
                intent,
                quantity,
                price,
                position.entry_price,
                leverage=leverage.get("leverage", self.leverage),
                account_equity=equity,
                notional=notional,
                quantity_step=float(precision),
            )
        except (Error, OSError) as error:
            self.logger.warning(
                f"{intent.symbol}交易准备失败 type={type(error).__name__} code={error_code(error)}"
            )
            return None
        except Exception:
            self.logger.exception(f"{intent.symbol}交易准备失败")
            return None

    @staticmethod
    def _response_result(order, response):
        intent = order.intent
        position = intent.position
        side = (
            position.close_side
            if intent.kind == ActionKind.CLOSE
            else position.open_side
        )
        expected = {
            "clientOrderId": order.client_order_id,
            "symbol": intent.symbol,
            "positionSide": position.position_side.value,
            "side": side.value,
        }
        if any(
            key in response and response[key] != value
            for key, value in expected.items()
        ):
            return ExecutionResult(ExecutionStatus.UNKNOWN)
        status = response.get("status")
        raw_quantity = response.get("executedQty")
        quantity = positive_number(raw_quantity)
        if status in ("CANCELED", "EXPIRED", "EXPIRED_IN_MATCH") and quantity is None:
            try:
                if Decimal(str(raw_quantity)).is_zero():
                    return ExecutionResult(ExecutionStatus.FAILED)
            except InvalidOperation:
                pass
            return ExecutionResult(ExecutionStatus.UNKNOWN)
        if status in ("FILLED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH"):
            fill = positive_number(response.get("avgPrice"))
            if fill is None and quantity:
                quote = positive_number(response.get("cumQuote"))
                if quote:
                    fill = positive_number(quote / quantity)
            return ExecutionResult(
                ExecutionStatus.FILLED,
                quantity or order.quantity,
                order.price,
                order.entry_price,
                order.ratio,
                response.get("origQty", order.quantity),
                executed_quantity=quantity,
                fill_price=fill,
                exchange_order_id=positive_integer(response.get("orderId")),
                exchange_update_ms=positive_integer(response.get("updateTime")),
                fully_executed=(
                    status == "FILLED"
                    and quantity == order.quantity
                    and positive_number(response.get("origQty", order.quantity))
                    == order.quantity
                ),
            )
        if status == "REJECTED":
            return ExecutionResult(ExecutionStatus.FAILED)
        return ExecutionResult(ExecutionStatus.UNKNOWN)

    @property
    def signal_revision(self):
        return self.gateway.clock.signal_revision

    def signal_still_valid(self, intent, signal):
        quote = self.market_data.retry_quote(intent.symbol, signal)
        if quote is None or quote != (
            signal.high,
            signal.low,
            intent.price,
            signal.volume,
        ):
            return False
        if (
            intent.kind == ActionKind.ADD
            and signal.oi_5m == "unavailable"
            and oi_stop_enabled(intent.position)
        ):
            current = self.market_data.cached_current_oi(intent.symbol)
            return current is None or current > intent.position.guard.open_interest
        return self.market_data.retry_oi_matches(intent.symbol, signal)

    def _retry_signal_valid(self, order, prior):
        intent, signal = order.intent, order.signal
        if signal is None or not order.client_order_id:
            return False
        if intent.kind != ActionKind.OPEN and (prior is None or prior.quantity is None):
            return False
        if intent.kind != ActionKind.CLOSE or signal.reversal is True:
            return self.signal_still_valid(intent, signal)
        quote = self.market_data.retry_quote(intent.symbol, signal)
        if quote is None:
            return False
        high, low, price, _ = quote
        held = intent.position
        if self._close_ratio(prior.quantity, intent.ratio, price) != order.ratio:
            return False
        oi_stop = isinstance(signal.oi_5m, OIReading)
        if not oi_stop and intent.take_profit_stage is None:
            return price_stop_hit(held, intent.price) and price_stop_hit(held, price)
        if oi_stop and not self.market_data.retry_oi_matches(intent.symbol, signal):
            return False
        if price_stop_hit(held, price):
            return oi_stop
        if (high, low) != (signal.high, signal.low):
            return False
        # N 仓重建当轮只按重建的持仓量阈值退出，不走普通持仓的分批止盈。
        if (
            oi_stop
            and held.strategy == (StrategyTag.N,)
            and isinstance(signal.recovered_oi_threshold, float)
        ):
            return signal.oi_5m.value <= signal.recovered_oi_threshold
        direction = 1 if held.position_side == PositionSide.LONG else -1
        return (
            profit_stage(held, price, intent.atr, direction) == intent.take_profit_stage
        )

    async def prepare_retry(self, order, prior):
        if not self._retry_signal_valid(order, prior):
            return None
        checked = await self.prepare(order.intent, expected_holding=prior)
        if checked is None or checked.no_position:
            return checked
        if (
            replace(checked, client_order_id=order.client_order_id, signal=order.signal)
            != order
        ):
            self.logger.warning(f"{order.intent.symbol}校时后订单参数变化，不再提交")
            return None
        return order

    async def submit_checked(self, order, prior, *, revision, retry, cancelled):
        def allowed_to_send():
            if not retry and revision == self.signal_revision:
                return True
            return not cancelled() and self._retry_signal_valid(order, prior)

        return await self.submit(order, dispatch=OrderDispatch(retry, allowed_to_send))

    async def submit(self, order, *, dispatch=None):
        intent = order.intent
        if order.no_position:
            return ExecutionResult(ExecutionStatus.NO_POSITION, remaining_quantity=0)
        side = (
            intent.position.close_side
            if intent.kind == ActionKind.CLOSE
            else intent.position.open_side
        )
        try:
            response = await self.gateway.submit(
                intent.symbol,
                side.value,
                intent.position.position_side.value,
                order.quantity,
                order.client_order_id,
                dispatch=dispatch,
            )
        except ClockRejection:
            return ExecutionResult(ExecutionStatus.REVALIDATE)
        except DispatchExpired:
            self.logger.warning(f"{intent.symbol}派发前条件失效，取消提交")
            return ExecutionResult(ExecutionStatus.FAILED)
        except asyncio.CancelledError:
            self.logger.warning(f"{intent.symbol}提交已取消，先查询订单确认结果")
            return await self.reconcile(order, immediate=True)
        except Exception as error:
            if self._definite_rejection(error):
                self.logger.warning(
                    f"{intent.symbol}订单明确拒绝 code:{error_code(error)}，持仓状态保持"
                )
                return ExecutionResult(ExecutionStatus.FAILED)
            self.logger.warning(
                f"{intent.symbol}订单结果待确认({type(error).__name__})，禁止重新提交"
            )
            return await self.reconcile(order, immediate=True)
        try:
            result = self._response_result(order, response)
        except (
            TypeError,
            AttributeError,
            KeyError,
            ValueError,
            ArithmeticError,
        ) as error:
            self.logger.warning(
                f"{intent.symbol}订单回报无法解析:{type(error).__name__}"
            )
        else:
            if result.status != ExecutionStatus.UNKNOWN:
                return result
        return await self.reconcile(order, immediate=True)

    @classmethod
    def _definite_rejection(cls, error):
        if isinstance(
            error,
            (
                RequiredError,
                UnauthorizedError,
                ForbiddenError,
                TooManyRequestsError,
                RateLimitBanError,
            ),
        ):
            return True
        code = error_code(error)
        return (
            isinstance(error, BadRequestError)
            and code is not None
            and (code in cls.DEFINITE_REJECTION_CODES or -1199 <= code <= -1100)
        )

    async def reconcile(self, order, *, immediate=False):
        symbol = order.intent.symbol
        client_id = order.client_order_id
        # 先消耗上次证据。查到订单、查询异常或佐证失败均从头累计。
        previous = self._missing_orders.pop(symbol, None)
        if order.receipt is not None:
            return order.receipt.result(order)
        try:
            response = await self.gateway.query_order(symbol, client_id)
            return self._response_result(order, response)
        except BadRequestError as error:
            if not immediate and client_id and error_code(error) == -2013:
                if previous != client_id:
                    self._missing_orders[symbol] = client_id
                else:
                    try:
                        if await self.gateway.confirm_no_exposure(symbol):
                            self.logger.warning(
                                f"{symbol}连续查无原单且已确认无挂单、无仓位"
                            )
                            return ExecutionResult(ExecutionStatus.ABSENT)
                    except Exception as check_error:
                        self.logger.warning(
                            f"{symbol}挂单或仓位复核失败:{type(check_error).__name__}"
                        )
            self.logger.warning(
                f"{symbol}订单查询未完成 code:{error_code(error)}，保留待确认状态"
            )
        except Exception as error:
            self.logger.warning(
                f"{symbol}订单查询未完成:{type(error).__name__}，保留待确认状态"
            )
        return ExecutionResult(ExecutionStatus.UNKNOWN)

    async def complete_result(self, order, result):
        if order.intent.kind == ActionKind.OPEN or not result.filled:
            return result
        latest = await self.gateway.position_amount(
            order.intent.symbol, order.intent.position.position_side.value
        )
        if latest is None:
            self.logger.warning(
                f"{order.intent.symbol}成交后持仓查询失败，保留已确认的状态"
            )
            return result
        average = positive_number(latest[1])
        if average is None and latest[0] == result.remaining_quantity:
            return result
        return replace(result, remaining_quantity=latest[0], average_price=average)
