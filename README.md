# sentiment-llm-pipeline

An end-to-end sentiment analysis pipeline built with **PyTorch (CPU)** and **Hugging Face (`transformers`)**.

Currently completed through Stage 2 (moving from high-level `pipeline()` inference to explicit tokenization, model inference, and Softmax postprocessing).

## Current Progress

- [x] **Stage 1 (`pipeline.py`)** — Baseline inference using Hugging Face's `pipeline()` API (`distilbert-base-uncased-finetuned-sst-2-english`) with Pandas output formatting.
- [x] **Stage 2 (`tokenizer_and_model.py`)** — Replaced the black-box `pipeline()` wrapper with explicit `AutoTokenizer`, `AutoModelForSequenceClassification`, `torch.no_grad()`, and Softmax inference.

## Architecture & Design Decisions

- **Explicit Tokenization & Inference:** Replacing `pipeline()` with `AutoTokenizer` and `AutoModel` gives full control over padding, truncation, batching, and raw logits—essential for production error handling and latency profiling.
- **CPU-Only PyTorch:** Targeting the CPU-only PyTorch wheel avoids multi-gigabyte CUDA dependencies, keeping the local environment lightweight and reproducible.

## Setup (CPU-Only PyTorch)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install transformers datasets pandas numpy

