from trading.domain.order import (
    ActionKind,
    AshareIntent,
    ExecutionResult,
    ExecutionStatus,
    PreparedOrder,
)
from trading.domain.position import ASHARE_LOT_SIZE
from trading.markets.base import TradeExecutor


class AshareExecutor(TradeExecutor):
    async def reconcile(self, order):
        return ExecutionResult(ExecutionStatus.FAILED)

    async def prepare(self, intent: AshareIntent, *, on_holding=None):
        held = intent.position
        inventory = held.inventory
        day = intent.trading_day
        quantity, ratio = ASHARE_LOT_SIZE, 1.0
        if intent.kind == ActionKind.CLOSE:
            quantity = inventory.sellable(day)
            if not quantity:
                return None
            ratio = quantity / inventory.shares
        elif intent.kind == ActionKind.ADD and (
            day <= held.date or day < inventory.last_buy_date
        ):
            return None
        return PreparedOrder(
            intent, quantity, intent.price, held.entry_price, ratio=ratio
        )

    async def submit(self, order):
        intent = order.intent
        average = remaining = None
        if intent.kind == ActionKind.ADD:
            average = intent.position.inventory.average_after_add(
                order.entry_price, order.price
            )
        elif intent.kind == ActionKind.CLOSE:
            remaining = intent.position.inventory.shares - order.quantity
        return ExecutionResult(
            ExecutionStatus.FILLED,
            order.quantity,
            order.price,
            order.entry_price,
            order.ratio,
            order.quantity,
            average,
            remaining,
            executed_quantity=order.quantity,
            fill_price=order.price,
        )
