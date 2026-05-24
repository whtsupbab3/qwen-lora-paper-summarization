import pandas as pd
import json
import os

SYSTEM_PROMPT = "You are a helpful assistant that summarizes scientific papers."
MAX_ARTICLE_CHARS = 20_000  # ~3k tokens; truncate long papers to fit context
DATA_DIR = "data"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def make_messages(article: str, abstract: str) -> list[dict]:
    article = article[:MAX_ARTICLE_CHARS]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Summarize the following paper:\n\n{article}"},
        {"role": "assistant", "content": abstract},
    ]


def process_split(split: str) -> None:
    df = pd.read_parquet(os.path.join(DATA_DIR, f"{split}.parquet"))
    df = df[df["article"].str.strip().ne("") & df["abstract"].str.strip().ne("")]

    out_path = os.path.join(OUTPUT_DIR, f"{split}.jsonl")
    with open(out_path, "w") as f:
        for _, row in df.iterrows():
            record = {"messages": make_messages(row["article"], row["abstract"])}
            f.write(json.dumps(record) + "\n")

    print(f"{split:>12}: {len(df):>7,} examples → {out_path}")


if __name__ == "__main__":
    for split in ("train", "validation", "test"):
        process_split(split)
    print("Done.")
