"""Simulates new data arriving: appends the next N test reviews to input_data."""
import argparse

from config import get_logger, load_test_sample
from db import connect, count_rows, insert_input_rows

logger = get_logger()


def add_rows(n, sample=None):
    sample = load_test_sample() if sample is None else sample
    conn = connect()
    start = count_rows(conn, "input_data")
    added = insert_input_rows(conn, sample, start=start, n=n)
    conn.close()
    if added:
        logger.info("Added %d new rows to input_data (ids %d-%d)", added, start + 1, start + added)
    else:
        logger.info("No more rows to add - all %d test reviews are in input_data", len(sample))
    return added


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100)
    add_rows(parser.parse_args().rows)
