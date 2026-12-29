# sentiment-llm-pipeline

An end-to-end sentiment analysis pipeline built with **PyTorch (CPU)**, **Hugging Face (`transformers`, `datasets`)**, **Pandas**, and **SQLite**.

Currently completed through **Stage 3**: moving from high-level `pipeline()` inference to explicit tokenization/model control, real dataset EDA, and SQLite persistence.

## Current Progress

- [x] **Stage 1 (`pipeline.py`)** — Baseline inference using Hugging Face's `pipeline()` API (`distilbert-base-uncased-finetuned-sst-2-english`) with Pandas output formatting.
- [x] **Stage 2 (`tokenizer_and_model.py`)** — Replaced the black-box `pipeline()` wrapper with explicit `AutoTokenizer`, `AutoModelForSequenceClassification`, `torch.no_grad()`, and Softmax inference.
- [x] **Stage 3 (`data_prep.py`)** — Loaded the `nyu-mll/glue` (`sst2`) validation split (872 rows), ran Pandas EDA (null check, class balance, text lengths), and saved cleaned data into SQLite (`llm_project.db`).

## Architecture & Design Decisions

- **Explicit Tokenization & Inference:** Replacing `pipeline()` with `AutoTokenizer` and `AutoModel` gives full control over padding, truncation, batching, and raw logits—essential for production error handling and latency profiling.
- **SQLite Persistence:** Caching the cleaned dataset in `llm_project.db` lets downstream evaluation scripts query splits directly with SQL instead of re-downloading from the Hub.
- **CPU-Only PyTorch:** Targeting the CPU-only PyTorch wheel avoids multi-gigabyte CUDA dependencies, keeping the local environment lightweight and reproducible.

## Setup (CPU-Only PyTorch)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install transformers datasets pandas numpy

