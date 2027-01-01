from pydantic import BaseModel, ConfigDict

from trading.domain.position import OrderSide, StrategyTag


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True)
    price: float
    timestamp: float
    side: OrderSide
    strategy: tuple[StrategyTag, ...]
    name: str
    bz_reference_high: float | None = None
    earliest_open_timestamp: float | None = None
    reopen_pending_date: str | None = None

    def is_reopen_cooldown_active(self, timestamp):
        return self.reopen_pending_date is not None or (
            self.earliest_open_timestamp is not None
            and timestamp < self.earliest_open_timestamp
        )
