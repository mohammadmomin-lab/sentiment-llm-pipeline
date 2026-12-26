# How I Learned LLMs

A hands-on learning log documenting how Large Language Models (Transformers) work under the hood using **PyTorch**, **Hugging Face (`transformers`, `datasets`)**, **NumPy**, and **Pandas**.

## Progress & Files

- **Stage 1 (`pipeline.py`)** — Running a pretrained DistilBERT sentiment-analysis model with Hugging Face's high-level `pipeline()` API and inspecting results in a Pandas DataFrame.
- **Stage 2 (`tokenizer_and_model.py`)** — Breaking open `pipeline()` to manually run `AutoTokenizer`, inspect WordPiece sub-word tokens (`[CLS]`, `[SEP]`, `[PAD]`, `##`), run a PyTorch forward pass (`torch.no_grad()`), and apply Softmax to raw logits.
- **Stage 3 (`data_prep.py`)** — Loading a real dataset (`glue`/`sst2`) from the Hugging Face Hub with `datasets` and performing EDA in Pandas *(next)*.

## What I've Learned So Far

1. **`pipeline()` is a wrapper** around three steps: Tokenization → Model Inference → Postprocessing (Softmax).
2. **Models must match their tokenizer:** Text is converted into `input_ids` and an `attention_mask` (`1` = real token, `0` = padding).
3. **Sub-word tokenization:** Unseen or newer words get split (e.g., `llm` → `ll`, `##m`; `pytorch` → `p`, `##yt`, `##or`, `##ch`).
4. **Logits vs. Probabilities:** The model outputs raw unnormalized scores (`logits`), and Softmax turns them into probabilities summing to `1.0`.

## Setup (CPU-only PyTorch)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install transformers datasets pandas numpy

