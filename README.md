# sentiment-llm-pipeline

An end-to-end sentiment analysis pipeline built with **PyTorch**, **Hugging Face (`transformers`, `datasets`)**, **scikit-learn**, **SQLite**, and **Docker**.

My first full-lifecycle LLM project—starting from understanding Transformers under the hood, benchmarking against a classical ML baseline, and packaging the final model as a reproducible, queryable service.

## Roadmap & Progress

- [x] **Stage 1 (`pipeline.py`)** — Baseline inference using Hugging Face's high-level `pipeline()` API (`distilbert-base-uncased-finetuned-sst-2-english`) with Pandas output formatting.
- [x] **Stage 2 (`_tokenizer_and_model.py`)** — Manual implementation of `AutoTokenizer` (WordPiece, `[CLS]`, `[SEP]`, `[PAD]`, `attention_mask`), PyTorch forward pass (`torch.no_grad()`), and Softmax over raw logits.
- [ ] **Stage 3 (`_data_prep.py`)** — Load `glue`/`sst2` from the Hugging Face Hub, run Pandas EDA, and store cleaned data in SQLite (`llm_project.db`).
- [ ] **Stage 4 (`_train_and_eval.py`)** — Build a **scikit-learn** (`TF-IDF + Logistic Regression`) baseline, fine-tune DistilBERT, compare metrics (`accuracy`, `F1`), and log runs to SQLite.
- [ ] **Stage 5 (`app.py` + `Dockerfile`)** — Wrap the inference service with SQLite prediction logging and package everything in a lightweight CPU-only Docker container.

## Key Concepts Learned So Far

1. **`pipeline()` is a wrapper** around three stages: Tokenization → Model Inference → Postprocessing (Softmax).
2. **Models must match their tokenizer:** Text is converted into `input_ids` and an `attention_mask` (`1` = real token, `0` = padding).
3. **Sub-word tokenization (WordPiece):** Unfamiliar words split with `##` (e.g., `llm` → `ll`, `##m`; `pytorch` → `p`, `##yt`, `##or`, `##ch`).
4. **Logits vs. Probabilities:** Raw model outputs (`logits`) are unnormalized scores; Softmax turns them into probabilities summing to `1.0`.

## Setup (CPU-only PyTorch)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install transformers datasets pandas numpy scikit-learn

