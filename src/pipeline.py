import pandas as pd
from transformers import pipeline

# Load a pretrained sentiment-analysis model (DistilBERT)
classifier = pipeline("sentiment-analysis")

texts = [
    "Building a real LLM project with PyTorch and Hugging Face is awesome!",
    "Installing giant Python packages takes forever.",
    "I finally understand what tokenizers and pipelines actually do."
]

# Run inference
results = classifier(texts)

# Put results into a Pandas DataFrame to inspect cleanly
df = pd.DataFrame({
    "text": texts,
    "label": [r["label"] for r in results],
    "confidence": [round(r["score"], 4) for r in results]
})

print(df)