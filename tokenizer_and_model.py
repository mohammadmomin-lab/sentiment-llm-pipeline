import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# 1. Load the tokenizer and model separately
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

texts = [
    "Building a real LLM project with PyTorch and Hugging Face is awesome!",
    "Installing giant Python packages takes forever."
]

# 2. Preprocess: convert text -> PyTorch tensors
inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
print("--- Tokenizer Output ---")
print("input_ids:\n", inputs["input_ids"])
print("attention_mask:\n", inputs["attention_mask"])

# Decode the first sentence back to see the exact tokens (notice [CLS], [SEP], [PAD])
print("\nTokens for sentence 1:")
print(tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))

# 3. Inference: run forward pass without tracking gradients
with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits
print("\n--- Raw Logits ---")
print(logits)

# 4. Postprocess: apply Softmax to convert logits -> probabilities
probs = torch.softmax(logits, dim=-1).numpy()
labels = model.config.id2label  # {0: 'NEGATIVE', 1: 'POSITIVE'}

print("\n--- Final Predictions ---")
for text, p in zip(texts, probs):
    pred_id = int(np.argmax(p))
    print(f"Text: {text}")
    print(f"  -> {labels[pred_id]} (confidence: {p[pred_id]:.4f}) | probs: {np.round(p, 4)}")
