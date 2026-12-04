"""Runs the batch prediction automatically every INTERVAL_MINUTES minutes.

    python src/scheduler.py                 # predict every 5 minutes
    python src/scheduler.py --interval 10   # every 10 minutes
    python src/scheduler.py --simulate 50   # also add 50 new reviews before each run (demo)
"""
import argparse
import time

import schedule

from add_data import add_rows
from config import INTERVAL_MINUTES, get_logger
from predict import run_batch

logger = get_logger()


def job(simulate):
    try:
        if simulate:
            add_rows(simulate)
        run_batch()
    except Exception:
        logger.exception("Batch run failed")   # keep scheduler alive, next run will retry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=INTERVAL_MINUTES, help="minutes between runs")
    parser.add_argument("--simulate", type=int, default=0, help="new rows to add before each run")
    args = parser.parse_args()

    logger.info("Scheduler started: batch prediction every %d min", args.interval)
    job(args.simulate)                                         # first run right away
    schedule.every(args.interval).minutes.do(job, args.simulate)

    while True:
        schedule.run_pending()
        time.sleep(1)


if __name__ == "__main__":
    main()
