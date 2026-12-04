"""Database layer (SQLite): table creation and inserts."""
import sqlite3

import pandas as pd

from config import DB_PATH

PREDICTIONS_DDL = """
CREATE TABLE IF NOT EXISTS predictions (
    id                   INTEGER PRIMARY KEY REFERENCES input_data(id),
    prediction           INTEGER NOT NULL,
    prediction_timestamp TEXT    NOT NULL
)
"""


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _sql_type(dtype):
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_integer_dtype(dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(dtype):
        return "REAL"
    return "TEXT"


def create_tables(conn, features):
    """input_data: id + one column per feature; predictions: id, prediction, prediction_timestamp."""
    cols = ",\n    ".join(f'"{c}" {_sql_type(t)}' for c, t in features.dtypes.items())
    conn.execute(f"""
CREATE TABLE IF NOT EXISTS input_data (
    id INTEGER PRIMARY KEY,
    {cols}
)""")
    conn.execute(PREDICTIONS_DDL)
    conn.commit()


def count_rows(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def insert_input_rows(conn, sample, start, n):
    """Insert rows sample[start:start+n] into input_data, id = position in sample + 1."""
    chunk = sample.iloc[start:start + n].copy()
    if chunk.empty:
        return 0
    chunk.insert(0, "id", range(start + 1, start + 1 + len(chunk)))
    chunk.to_sql("input_data", conn, if_exists="append", index=False)
    conn.commit()
    return len(chunk)
