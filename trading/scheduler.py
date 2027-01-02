"""每个市场单独调度行情扫描和持仓日报。"""

import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler


def start_scheduler(engines):
    scheduler = AsyncIOScheduler(timezone="Asia/Shanghai")
    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    for engine in engines:
        strategy = engine.strategy
        schedule = {
            "day_of_week": strategy.WEEKDAYS,
            "second": 0,
            "max_instances": 1,
            "coalesce": True,
        }
        scheduler.add_job(
            engine.run_market_cycle,
            "cron",
            hour=strategy.CYCLE_HOURS,
            minute="*",
            misfire_grace_time=10,
            name=f"{strategy.MARKET} 行情扫描",
            **schedule,
        )
        scheduler.add_job(
            engine.push_daily_report,
            "cron",
            hour=strategy.DAILY_HOUR,
            minute=strategy.DAILY_MINUTE,
            misfire_grace_time=300,
            name=f"{strategy.MARKET} 每日持仓",
            **schedule,
        )
    scheduler.start()
    return scheduler
