"""Creates the database and fills input_data with the first part of the held-out test reviews."""
import argparse

from config import DB_PATH, get_logger, load_test_sample
from db import connect, count_rows, create_tables, insert_input_rows

logger = get_logger()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=500, help="how many reviews to load initially")
    parser.add_argument("--reset", action="store_true", help="delete existing database first")
    args = parser.parse_args()

    if args.reset and DB_PATH.exists():
        DB_PATH.unlink()
        logger.info("Old database removed")

    sample = load_test_sample()
    conn = connect()
    create_tables(conn, sample)

    if count_rows(conn, "input_data") > 0:
        logger.info("input_data already has rows - nothing loaded (use --reset to start over)")
    else:
        n = insert_input_rows(conn, sample, start=0, n=args.rows)
        logger.info("Database %s created, %d rows loaded into input_data", DB_PATH.name, n)
    conn.close()


if __name__ == "__main__":
    main()
