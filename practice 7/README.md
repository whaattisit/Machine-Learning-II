# Practical Task 7 — Batch Prediction Pipeline

A batch prediction pipeline that works like a real-world ML system. A fine-tuned DistilBERT + classification layer model predicts the star rating (1–5) of Amazon Echo 2 reviews. The pipeline reads reviews from a database, predicts their ratings and writes the results back on a schedule.

## Project structure

| File | Purpose |
|---|---|
| practice7.ipynb | data preparation, fine-tuning DistilBERT with a custom classification layer, evaluation, saving to ./model |
| src/model.py | the model class (DistilBertWithClassifier), the same as in the notebook |
| src/config.py | paths and settings (DB path, model dir, interval, batch size) |
| src/db.py | creates tables, inserts rows |
| src/init_db.py | creates predictions.db and loads the held-out test reviews into input_data |
| src/predict.py | **batch prediction script** |
| src/add_data.py | simulates new data arriving (appends more reviews to input_data) |
| src/scheduler.py | runs predict.py automatically every N minutes (Python schedule) |
| crontab.example | the same thing with cron |

## Model

- Encoder: distilbert-base-uncased (fine-tuned, all layers trainable)
- Classification layer on the [CLS] token: Dropout → Linear(768, 256) → ReLU → Dropout → Linear(256, 5)
- Labels: rating 1..5 → classes 0..4; the pipeline maps predictions back to ratings 1..5
- Training: Hugging Face Trainer, 3 epochs, evaluated on the validation set every epoch, best epoch picked by weighted F1
- Test: 1000 reviews held out from training. Only these go into the database, so the pipeline predicts on data the model has never seen.

## Database (SQLite, predictions.db)

**input_data**: id + one column per feature (pageurl, title, review_text, review_color, user_verified, review_date, review_useful_count, configuration_text, declaration_text). The target Rating is not stored.

**predictions**: id (same as input_data.id), prediction (rating 1–5), prediction_timestamp (UTC, ISO-8601)

## How to run

bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. train and save the model -> ./model
jupyter notebook practice7.ipynb   # Run All

# 2. create the database, load the first 500 test reviews
python src/init_db.py

# 3. one batch run
python src/predict.py

# 4. automatic runs every 5 minutes
python src/scheduler.py
#    demo: add 50 new reviews before every run, every 1 minute
python src/scheduler.py --interval 1 --simulate 50


predict.py only processes rows that have no prediction yet, so repeated scheduled runs never predict the same row twice. When new rows arrive (python src/add_data.py --rows 100), the next run picks them up.

Cron instead of the Python scheduler: see crontab.example.

## Checking the results

bash
sqlite3 predictions.db "SELECT i.id, substr(i.review_text, 1, 60), p.prediction, p.prediction_timestamp
                        FROM input_data i JOIN predictions p ON p.id = i.id LIMIT 10;"


Logs of every run: logs/pipeline.log.

## Note on the model files

model/model.safetensors is about 270 MB. GitHub rejects files over 100 MB, so model/ is in .gitignore. To get it back, run the notebook. Or, to commit it, use Git LFS (git lfs track "model/*.safetensors").
