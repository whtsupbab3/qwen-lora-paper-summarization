from datasets import load_dataset
import os

DATASET_ID = "ccdv/arxiv-summarization"
OUTPUT_DIR = "data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Downloading {DATASET_ID} (full dataset — this may take a while)...")
dataset = load_dataset(DATASET_ID)

print(f"\nDataset info:\n{dataset}")

for split in dataset:
    out_path = os.path.join(OUTPUT_DIR, f"{split}.parquet")
    dataset[split].to_parquet(out_path)
    print(f"Saved {split}: {len(dataset[split]):,} examples → {out_path}")

print("\nDone.")
