import asyncio
import math
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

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
from trading.markets.binance.records import (
    MarketLimits,
    error_code,
    exchange_decimal,
    verified_holding,
)
from trading.strategy.autobn.management import profit_stage
from trading.strategy.protection import (
    crosses_add_threshold,
    oi_stop_enabled,
    price_stop_hit,
)

_UNKNOWN = ExecutionResult(ExecutionStatus.UNKNOWN)
_FAILED = ExecutionResult(ExecutionStatus.FAILED)


def _unfilled(response):
    # 拒单可省略成交量；撤销和过期也可能部分成交，必须明确返回零。
    default = 0 if response["status"] == "REJECTED" else None
    if exchange_decimal(response.get("executedQty", default)) != 0:
        return _UNKNOWN
    if any(
        exchange_decimal(response.get(key, 0)) != 0 for key in ("cumQuote", "avgPrice")
    ):
        return _UNKNOWN
    return _FAILED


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
            -4004,
            -4005,
            -4023,
            -4164,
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

    def _limits(self, symbol):
        lookup = getattr(self.market_data, "market_limits", None)
        limits = lookup(symbol) if lookup else None
        if isinstance(limits, MarketLimits):
            return limits
        return MarketLimits(precision=self.market_data.precision(symbol))

    @staticmethod
    def _remaining_notional(raw, positions, price):
        cap = exchange_decimal(raw)
        if cap is None or cap <= 0:
            return None
        if not positions:
            return cap
        # 同向仓位只扣一次，账户名义价值和最新标记价估值取较大者。
        row = positions[0]
        reported = exchange_decimal(row.get("notional", 0))
        amount = exchange_decimal(row.get("positionAmt", 0))
        if reported is None or amount is None or not (reported or amount):
            return None
        return cap - max(abs(reported), abs(amount) * price)

    def _increase_sizes(self, held, mark, equity, available, limits):
        def target(number):
            price, capital = number(mark), number(equity)
            loss_gap = abs(price - number(held.stop_loss))
            profit_gap = abs(number(held.take_profit) - price)
            loss = capital * number(self.RISK_PER_TRADE) / loss_gap
            profit = capital * number(self.TARGET_PROFIT_RATIO) / profit_gap
            cap = number(available) * number(self.MAX_POSITION_RATIO) / price
            return min((loss + profit) / 2, cap)

        exact = target(lambda value: Fraction(str(value)))
        step = limits.step or limits.precision
        aligned = (exact // Fraction(step)) * step
        previous = limits.original_size(target(float))
        if previous is None:
            return aligned, aligned
        # 两种舍入都不能放大委托，也不能靠少算一步绕过交易所上限。
        return min(previous, aligned), max(previous, aligned)

    def _close_ratio(self, amount, ratio, price):
        return 1 if amount * ratio * price < self.MIN_NOTIONAL else ratio

    def _healthy(self, account, rows, notional):
        margin = account.get("maintenance")
        if margin is None:
            rate = Fraction(str(self.MAINTENANCE_MARGIN_RATE))
            margin = Fraction(notional) * rate
            for row in rows:
                reported = "maintMargin" in row
                amount = exchange_decimal(
                    row.get("maintMargin" if reported else "notional")
                )
                if not amount or (reported and amount < 0):
                    return False
                margin += Fraction(amount) if reported else abs(Fraction(amount)) * rate
        elif isinstance(margin, bool) or not 0 <= margin < math.inf:
            return False
        else:
            margin = Fraction(str(margin))
        equity = Fraction(str(account["equity"]))
        return round(max(0, 1 - margin / equity) * 100) >= self.health4open

    async def prepare(self, intent, *, on_holding=None, expected_holding=None):
        try:
            if intent.kind == ActionKind.CLOSE:
                return await self._prepare_close(intent, on_holding, expected_holding)
            return await self._prepare_increase(intent, on_holding, expected_holding)
        except (Error, OSError) as error:
            self.logger.warning(
                f"{intent.symbol}交易准备失败 type={type(error).__name__} code={error_code(error)}"
            )
        except Exception:
            self.logger.exception(f"{intent.symbol}交易准备失败")
        return None

    @staticmethod
    def _close_within_limits(limits, size, price):
        return (
            limits.min_qty <= size <= limits.max_qty
            and size * Decimal(str(price)) <= limits.max_notional
            and limits.on_grid(size)
        )

    async def _prepare_close(self, intent, on_holding, expected):
        symbol, held = intent.symbol, intent.position
        actual = await self.gateway.position_amount(symbol, held.position_side.value)
        if actual is None:
            self.logger.warning(f"{symbol}查询持仓数量失败")
            return None
        amount, entry = actual
        if not amount:
            return PreparedOrder(intent, 0, intent.price, entry, no_position=True)
        evidence = VerifiedHolding(quantity=amount, entry_price=positive_number(entry))
        if expected is not None and evidence != expected:
            return None
        if on_holding is not None:
            on_holding(evidence)
        ratio = self._close_ratio(amount, intent.ratio, intent.price)
        limits = self._limits(symbol)
        step = limits.step or limits.precision
        size = Decimal(str(amount))
        if ratio != 1:
            if not step:
                self.logger.warning(f"{symbol} 缺少精度，暂缓部分平仓")
                return None
            size = limits.original_size(amount * ratio)
            if size is None:
                target = Fraction(str(amount)) * Fraction(str(ratio))
                size = (target // Fraction(step)) * step
            if size <= 0:
                self.logger.warning(f"{symbol} 部分平仓不足一个步长")
                return None
        if not self._close_within_limits(limits, size, intent.price):
            self.logger.warning(
                f"{symbol}平仓数量{size}不符合交易所限制，仍按原量尝试，可能被拒"
            )
        quantity = float(size) if step else amount
        return PreparedOrder(
            intent,
            quantity,
            intent.price,
            entry if entry > 0 else held.entry_price,
            ratio,
            close_account_entry=evidence.entry_price if held.pending_cost else None,
            quantity_step=float(step) if step is not None else None,
        )

    async def _prepare_increase(self, intent, on_holding, expected):
        symbol, held = intent.symbol, intent.position
        adding = intent.kind == ActionKind.ADD
        if adding and (
            held.pending_cost is not None
            or not positive_number(intent.atr)
            or not positive_number(intent.price)
        ):
            return None
        limits = self._limits(symbol)
        step = limits.step or limits.precision
        if (
            not limits.valid
            or not step
            or not (0 < held.stop_loss < math.inf and 0 < held.take_profit < math.inf)
        ):
            return None
        rows = await self.gateway.positions()
        active = [row for row in rows if row.get("symbol") == symbol]
        if active and (not adding or len(active) > 1):
            self.market_data.require_position_recovery(symbol)
            if adding:
                self.logger.warning(f"{symbol} 存在双向仓位，取消加仓并等待账户核对")
            else:
                self.logger.error(
                    f"{symbol} 账户已有持仓但本地无对应策略记录，拒绝重复开仓；需要恢复策略状态"
                )
            return None
        if adding:
            if not active or active[0]["positionSide"] != held.position_side.value:
                if active:
                    self.market_data.require_position_recovery(symbol)
                self.logger.warning(
                    f"{symbol} 已确认对应方向无持仓，取消加仓并清理本地旧记录"
                )
                return PreparedOrder(
                    intent, 0, intent.price, held.entry_price, no_position=True
                )
            evidence = verified_holding(active[0])
            if evidence.entry_price is None or not crosses_add_threshold(
                held.position_side, intent.price, evidence.entry_price, intent.atr
            ):
                self.logger.warning(
                    f"{symbol} 最新账户均价无效或不满足加仓条件，取消加仓"
                )
                return None
            if expected is not None and evidence != expected:
                return None
            if on_holding is not None:
                on_holding(evidence)
        api = self.gateway.market_client.rest_api
        account, mark = await asyncio.gather(
            self.gateway.account(), self.gateway.call(api.mark_price, symbol=symbol)
        )
        available, equity = account["available"], account["equity"]
        price = positive_number(mark["markPrice"]) if mark else None
        if (
            not price
            or not 0 < available < math.inf
            or not 0 < equity < math.inf
            or account.get("status", "NORMAL") != "NORMAL"
        ):
            return None
        low, high = held.stop_loss, held.take_profit
        if held.position_side == PositionSide.SHORT:
            low, high = high, low
        if not low < price < high:
            self.logger.warning(f"{symbol}标记价不在止损与止盈之间，取消本次开仓或加仓")
            return None
        mark_price = Decimal(str(mark["markPrice"]))
        size, ceiling = self._increase_sizes(
            held, mark_price, equity, available, limits
        )
        value, upper_value = size * mark_price, ceiling * mark_price
        if not (
            limits.min_qty <= size
            and ceiling <= limits.max_qty
            and max(self.MIN_NOTIONAL, limits.min_notional) <= value
            and upper_value <= limits.max_notional
        ):
            self.logger.warning(f"{symbol}数量或名义价值不满足下单限制，取消开仓或加仓")
            return None
        quantity = float(size)
        notional = float(value) if limits.step else quantity * price
        if (
            not math.isfinite(notional)
            or Decimal(str(quantity)) != size
            or notional / self.leverage > available
            or not self._healthy(account, rows, value)
        ):
            return None
        leverage = await self.gateway.change_leverage(symbol, self.leverage)
        if (
            leverage.get("symbol", symbol) != symbol
            or leverage.get("leverage") != self.leverage
        ):
            self.logger.warning(f"{symbol}杠杆回报不符，取消开仓或加仓")
            return None
        if "maxNotionalValue" in leverage:
            room = self._remaining_notional(
                leverage["maxNotionalValue"], active, mark_price
            )
            if room is None or upper_value > room:
                self.logger.warning(f"{symbol}杠杆额度无效或不足，取消开仓或加仓")
                return None
        return PreparedOrder(
            intent,
            quantity,
            price,
            held.entry_price,
            leverage=self.leverage,
            account_equity=float(equity) if isinstance(equity, Decimal) else equity,
            notional=notional,
            quantity_step=float(step),
        )

    @staticmethod
    def _response_result(order, response):
        if not isinstance(response, dict):
            return _UNKNOWN
        intent = order.intent
        expected = {
            "clientOrderId": order.client_order_id,
            "symbol": intent.symbol,
            "positionSide": intent.position.position_side.value,
            "side": intent.order_side.value,
        }
        if any(response.get(key, value) != value for key, value in expected.items()):
            return _UNKNOWN
        status = response.get("status")
        raw_quantity = response.get("executedQty")
        if status == "REJECTED":
            return _unfilled(response)
        filled = status == "FILLED"
        if not filled and status not in ("CANCELED", "EXPIRED", "EXPIRED_IN_MATCH"):
            return _UNKNOWN
        quantity = positive_number(raw_quantity)
        if not filled and quantity is None:
            return _unfilled(response)
        fill = positive_number(response.get("avgPrice"))
        if fill is None and quantity:
            quote = positive_number(response.get("cumQuote"))
            if quote:
                fill = positive_number(quote / quantity)
        original = response.get("origQty", order.quantity)
        return ExecutionResult(
            ExecutionStatus.FILLED,
            quantity or order.quantity,
            order.price,
            order.entry_price,
            order.ratio,
            original,
            executed_quantity=quantity,
            fill_price=fill,
            exchange_order_id=positive_integer(response.get("orderId")),
            exchange_update_ms=positive_integer(response.get("updateTime")),
            fully_executed=(
                filled
                and quantity == order.quantity
                and positive_number(original) == order.quantity
            ),
        )

    @property
    def signal_revision(self):
        return self.gateway.clock.signal_revision

    def quote_still_valid(self, intent, signal):
        quote = self.market_data.retry_quote(intent.symbol, signal)
        return quote is not None and quote == (
            signal.high,
            signal.low,
            intent.price,
            signal.volume,
        )

    def signal_still_valid(self, intent, signal):
        if not self.quote_still_valid(intent, signal):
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
            order.intent.kind == ActionKind.CLOSE
            and order.intent.ratio == 1
            and order.quantity_step is None
            and checked.quantity_step is not None
            and self._close_within_limits(
                self._limits(order.intent.symbol),
                Decimal(str(checked.quantity)),
                checked.price,
            )
        ):
            # 首次全平未获步长；补齐的规则只用于验证原量，不是新增的委托参数。
            checked = replace(checked, quantity_step=None)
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
        try:
            response = await self.gateway.submit(
                intent.symbol,
                intent.order_side.value,
                intent.position.position_side.value,
                order.quantity,
                order.client_order_id,
                dispatch=dispatch,
            )
            result = self._response_result(order, response)
            if result.status != ExecutionStatus.UNKNOWN:
                return result
        except ClockRejection:
            return ExecutionResult(ExecutionStatus.REVALIDATE)
        except DispatchExpired as error:
            self.logger.warning(
                f"{intent.symbol}派发前中止 type={type(error.__cause__ or error).__name__}，持仓状态保持"
            )
            return _FAILED
        except (Exception, asyncio.CancelledError) as error:
            if self._definite_rejection(error):
                self.logger.warning(
                    f"{intent.symbol}订单明确拒绝 code:{error_code(error)}，持仓状态保持"
                )
                return _FAILED
            self.logger.warning(
                f"{intent.symbol}订单结果待确认({type(error).__name__})，禁止重新提交"
            )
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
        except Exception as error:
            code = error_code(error)
            self.logger.warning(
                f"{symbol}订单查询未完成 type={type(error).__name__} code={code}"
            )
            if (
                immediate
                or not client_id
                or not isinstance(error, BadRequestError)
                or code != -2013
            ):
                return _UNKNOWN
        if previous != client_id:
            self._missing_orders[symbol] = client_id
            return _UNKNOWN
        try:
            if await self.gateway.confirm_no_exposure(symbol):
                self.logger.warning(f"{symbol}连续查无原单且已确认无挂单、无仓位")
                return ExecutionResult(ExecutionStatus.ABSENT)
        except Exception as error:
            self.logger.warning(f"{symbol}挂单或仓位复核失败:{type(error).__name__}")
        return _UNKNOWN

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
