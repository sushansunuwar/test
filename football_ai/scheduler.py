from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from football_ai.collector import sync_all

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def scheduled_sync():
    result = sync_all()
    print(result, flush=True)


def main():
    timezone_name = os.getenv("FOOTBALL_TIMEZONE", "Asia/Kathmandu")
    hour = int(os.getenv("SYNC_HOUR", "4"))
    minute = int(os.getenv("SYNC_MINUTE", "15"))
    scheduler = BlockingScheduler(timezone=timezone_name)
    scheduler.add_job(scheduled_sync, CronTrigger(hour=hour, minute=minute, timezone=timezone_name), id="daily-football-data-sync", max_instances=1, coalesce=True, misfire_grace_time=3600)
    print(f"Daily football data sync scheduled at {hour:02d}:{minute:02d} ({timezone_name}). Running initial sync now.", flush=True)
    scheduled_sync()
    scheduler.start()


if __name__ == "__main__":
    main()
