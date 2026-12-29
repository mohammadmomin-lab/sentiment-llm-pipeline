import sqlite3
import pandas as pd
from datasets import load_dataset

# 1. Load a real sentiment dataset from Hugging Face Hub (SST-2 validation split)
# Using "validation" (872 rows) so it downloads and runs fast on CPU
dataset = load_dataset("nyu-mll/glue", "sst2", split="validation")

print("Dataset loaded:", dataset)

# 2. Convert to a Pandas DataFrame for EDA
df = dataset.to_pandas()

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Null Check ---")
print(df.isnull().sum())

# 3. Check class balance (0 = NEGATIVE, 1 = POSITIVE)
print("\n--- Label Distribution ---")
print(df["label"].value_counts().rename(index={0: "NEGATIVE", 1: "POSITIVE"}))

# 4. Check text lengths (characters & words)
df["char_len"] = df["sentence"].str.len()
df["word_len"] = df["sentence"].str.split().str.len()

print("\n--- Text Length Stats ---")
print(df[["char_len", "word_len"]].describe().round(2))

# 5. Save cleaned dataset to SQLite (llm_project.db)
db_path = "llm_project.db"
with sqlite3.connect(db_path) as conn:
    df[["idx", "sentence", "label", "char_len", "word_len"]].to_sql(
        "sst2_validation", conn, if_exists="replace", index=False
    )
    # Quick verification query straight from SQLite
    row_count = pd.read_sql("SELECT COUNT(*) AS count FROM sst2_validation", conn)
    print(f"\nSaved {row_count['count'][0]} rows to {db_path} (table: sst2_validation)")
