import sqlite3
import time
from datetime import datetime, timezone


import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DB_PATH = "llm_project.db"
MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# 1. Load cleaned SST-2 validation data from SQLite
with sqlite3.connect(DB_PATH) as conn:
    df = pd.read_sql("SELECT sentence, label FROM sst2_validation", conn)

X_train, X_test, y_train, y_test = train_test_split(
    df["sentence"].tolist(),
    df["label"].to_numpy(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)
print(f"Loaded {len(df)} rows from SQLite -> Train: {len(X_train)}, Test: {len(X_test)}")

# 2. Baseline: scikit-learn TF-IDF + Logistic Regression
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train_tfidf, y_train)

t0 = time.perf_counter()
baseline_preds = clf.predict(X_test_tfidf)
baseline_latency_ms = ((time.perf_counter() - t0) * 1000) / len(X_test)

baseline_acc = accuracy_score(y_test, baseline_preds)
baseline_f1 = f1_score(y_test, baseline_preds)

# 3. Transformer: DistilBERT (CPU inference) on the exact same test split
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

t0 = time.perf_counter()
distilbert_preds = []
batch_size = 32

with torch.no_grad():
    for i in range(0, len(X_test), batch_size):
        batch = X_test[i : i + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
        logits = model(**inputs).logits
        preds = torch.argmax(logits, dim=-1).numpy()
        distilbert_preds.extend(preds.tolist())

distilbert_latency_ms = ((time.perf_counter() - t0) * 1000) / len(X_test)
distilbert_acc = accuracy_score(y_test, distilbert_preds)
distilbert_f1 = f1_score(y_test, distilbert_preds)

# 4. Log both runs into SQLite (table: model_runs)
run_date = datetime.now(timezone.utc).isoformat(timespec="seconds")
runs_df = pd.DataFrame(
    [
        {
            "run_date": run_date,
            "model_name": "TF-IDF + LogisticRegression",
            "test_samples": len(X_test),
            "accuracy": round(baseline_acc, 4),
            "f1_score": round(baseline_f1, 4),
            "cpu_latency_ms": round(baseline_latency_ms, 3),
        },
        {
            "run_date": run_date,
            "model_name": "DistilBERT (SST-2)",
            "test_samples": len(X_test),
            "accuracy": round(distilbert_acc, 4),
            "f1_score": round(distilbert_f1, 4),
            "cpu_latency_ms": round(distilbert_latency_ms, 3),
        },
    ]
)

with sqlite3.connect(DB_PATH) as conn:
    runs_df.to_sql("model_runs", conn, if_exists="append", index=False)
    print("\n--- Logged Benchmark Results (from SQLite: model_runs) ---")
    print(pd.read_sql("SELECT model_name, test_samples, accuracy, f1_score, cpu_latency_ms FROM model_runs", conn))
    
