"""Batch prediction script.

connects to the database -> reads new rows from input_data -> loads the trained model ->
generates predictions -> writes them into the predictions table.
Only rows that have no prediction yet are processed, so the script can run on a schedule.
"""
from datetime import datetime, timezone

import pandas as pd
import torch
from transformers import DistilBertTokenizer

from config import BATCH_SIZE, MAX_LENGTH, MODEL_DIR, TEXT_COLUMN, get_logger
from db import PREDICTIONS_DDL, connect
from model import DistilBertWithClassifier

logger = get_logger()

NEW_ROWS_QUERY = f"""
SELECT i.id, i.{TEXT_COLUMN}
FROM input_data AS i
LEFT JOIN predictions AS p ON p.id = i.id
WHERE p.id IS NULL
ORDER BY i.id
"""


def read_new_rows(conn):
    return pd.read_sql_query(NEW_ROWS_QUERY, conn)


def load_model(device):
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"No trained model in {MODEL_DIR} - run practice7.ipynb first")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertWithClassifier.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def predict(texts, tokenizer, model, device):
    ratings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(texts[i:i + BATCH_SIZE], truncation=True, padding=True,
                          max_length=MAX_LENGTH, return_tensors="pt").to(device)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        ratings.extend((logits.argmax(dim=-1) + 1).tolist())   # class 0..4 -> rating 1..5
    return ratings


def write_predictions(conn, ids, ratings):
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.executemany(
        "INSERT OR REPLACE INTO predictions (id, prediction, prediction_timestamp) VALUES (?, ?, ?)",
        [(int(i), int(r), timestamp) for i, r in zip(ids, ratings)],
    )
    conn.commit()


def run_batch():
    conn = connect()
    try:
        conn.execute(PREDICTIONS_DDL)
        rows = read_new_rows(conn)
        if rows.empty:
            logger.info("No new rows in input_data - nothing to predict")
            return 0

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Found %d new rows, loading model on %s", len(rows), device)
        tokenizer, model = load_model(device)

        texts = rows[TEXT_COLUMN].fillna("").astype(str).tolist()
        ratings = predict(texts, tokenizer, model, device)
        write_predictions(conn, rows["id"].tolist(), ratings)
        logger.info("Wrote %d predictions into predictions table", len(ratings))
        return len(ratings)
    finally:
        conn.close()


if __name__ == "__main__":
    run_batch()
