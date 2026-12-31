# sentiment-llm-pipeline

An end-to-end sentiment analysis pipeline built with **PyTorch (CPU)**, **Hugging Face (`transformers`, `datasets`)**, **scikit-learn**, **Pandas**, and **SQLite**.

Currently completed through **Stage 4**: benchmarking a classical ML baseline against a pretrained Transformer on real SST-2 data and logging evaluation metrics to SQLite.

## Current Progress

- [x] **Stage 1 (`pipeline.py`)** — Baseline inference using Hugging Face's `pipeline()` API (`distilbert-base-uncased-finetuned-sst-2-english`) with Pandas output formatting.
- [x] **Stage 2 (`tokenizer_and_model.py`)** — Replaced the black-box `pipeline()` wrapper with explicit `AutoTokenizer`, `AutoModelForSequenceClassification`, `torch.no_grad()`, and Softmax inference.
- [x] **Stage 3 (`data_prep.py`)** — Loaded the `nyu-mll/glue` (`sst2`) validation split (872 rows), ran Pandas EDA (null check, class balance, text lengths), and saved cleaned data into SQLite (`llm_project.db`).
- [x] **Stage 4 (`train_and_eval.py`)** — Benchmarked **TF-IDF + Logistic Regression** (`scikit-learn`) against **DistilBERT** on the same 175-row stratified test split and logged metrics + CPU latency to SQLite (`model_runs`).

## Benchmark Results (SST-2 Validation Test Split, n=175)

| Model | Accuracy | F1-Score | CPU Latency (ms / sample) |
| :--- | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 0.6571 | 0.6471 | 0.016 |
| DistilBERT (SST-2) | 0.9314 | 0.9348 | 42.341 |

## Architecture & Design Decisions

- **Classical Baseline vs. Transformer:** Comparing **TF-IDF + Logistic Regression** against **DistilBERT** quantifies the real-world trade-off between **CPU inference latency** (~2,646× faster for TF-IDF) and **classification accuracy/F1** (+27.4% accuracy for DistilBERT).
- **Explicit Tokenization & Inference:** Replacing `pipeline()` with `AutoTokenizer` and `AutoModel` gives full control over padding, truncation, batching, and raw logits.
- **SQLite Persistence:** Storing the cleaned dataset (`sst2_validation`) and benchmark runs (`model_runs`) in `llm_project.db` keeps everything queryable with SQL.
- **CPU-Only PyTorch:** Targeting the CPU-only PyTorch wheel avoids multi-gigabyte CUDA dependencies, keeping the environment lightweight and reproducible.

## Setup (CPU-Only PyTorch)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install transformers datasets pandas numpy scikit-learn
# Stage 1: High-level pipeline() inference
python3 pipeline.py

# Stage 2: Manual AutoTokenizer + AutoModel + Softmax
python3 tokenizer_and_model.py

# Stage 3: Load SST-2, run Pandas EDA, and save to llm_project.db
python3 data_prep.py

# Stage 4: Benchmark TF-IDF + LogReg vs. DistilBERT and log to SQLite
python3 train_and_eval.py
