"""Shared settings and helpers for the batch prediction pipeline."""
import logging
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT / "Amazon Echo 2 Reviews.csv"
DB_PATH = ROOT / "predictions.db"
MODEL_DIR = ROOT / "model"
LOG_DIR = ROOT / "logs"

RANDOM_STATE = 42           # same as in the notebook -> same held-out test sample
TEST_SIZE = 1000
TEXT_COLUMN = "review_text"
TARGET_COLUMN = "Rating"
BATCH_SIZE = 32
MAX_LENGTH = 512
INTERVAL_MINUTES = 5


def get_logger(name="pipeline"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    LOG_DIR.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def _normalize(name):
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()
    return name or "col"


def load_test_sample():
    """The same 1000 reviews the notebook holds out as df_test (never seen in training).

    Returns all feature columns (target 'Rating' removed), column names in snake_case,
    review text column renamed to 'review_text'.
    """
    df = pd.read_csv(CSV_PATH)
    text_col = df.columns[2]

    df = df.dropna(subset=[text_col, TARGET_COLUMN]).copy()
    df[text_col] = df[text_col].astype(str)
    df_test = df.sample(TEST_SIZE, random_state=RANDOM_STATE)

    df_test = df_test.drop(columns=[TARGET_COLUMN]).rename(columns={text_col: TEXT_COLUMN})
    df_test.columns = [_normalize(c) for c in df_test.columns]
    df_test = df_test.rename(columns={"id": "source_id"})  # 'id' is reserved for our key
    return df_test.reset_index(drop=True)
