"""
Baseline evaluation: Qwen2.5-7B-Instruct (no fine-tuning) on arxiv-summarization test set.
Outputs ROUGE-1, ROUGE-2, ROUGE-L to results/baseline_rouge.json.
"""

import json
import os
import random
import time

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
TEST_JSONL = "data/processed/test.jsonl"
RESULTS_DIR = "results"
N_SAMPLES = 200
SEED = 42
MAX_ARTICLE_CHARS = 20_000  # matches prepare_data.py
MAX_NEW_TOKENS = 256
SYSTEM_PROMPT = "You are a helpful assistant that summarizes scientific papers."


def load_test_samples(path: str, n: int, seed: int) -> list[dict]:
    with open(path) as f:
        records = [json.loads(line) for line in f]
    random.seed(seed)
    return random.sample(records, n)


def extract_article_and_reference(record: dict) -> tuple[str, str]:
    messages = record["messages"]
    # user turn contains the article, assistant turn is the reference summary
    user_content = next(m["content"] for m in messages if m["role"] == "user")
    reference = next(m["content"] for m in messages if m["role"] == "assistant")
    article = user_content.removeprefix("Summarize the following paper:\n\n")
    return article, reference


def build_prompt(tokenizer, article: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Summarize the following paper:\n\n{article}"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = select_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    print(f"Device: {device}  |  dtype: {dtype}")

    print(f"Loading model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()

    samples = load_test_samples(TEST_JSONL, N_SAMPLES, SEED)
    print(f"Loaded {len(samples)} test samples (seed={SEED})")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    t0 = time.time()
    for i, record in enumerate(samples):
        article, reference = extract_article_and_reference(record)
        prompt = build_prompt(tokenizer, article)

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        result = scorer.score(reference, generated)
        scores["rouge1"].append(result["rouge1"].fmeasure)
        scores["rouge2"].append(result["rouge2"].fmeasure)
        scores["rougeL"].append(result["rougeL"].fmeasure)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            avg_r1 = sum(scores["rouge1"]) / len(scores["rouge1"])
            print(f"  [{i+1}/{len(samples)}]  {elapsed:.0f}s elapsed  |  ROUGE-1 so far: {avg_r1:.4f}")

    avg = {k: sum(v) / len(v) for k, v in scores.items()}
    output = {
        "model": MODEL_ID,
        "n_samples": N_SAMPLES,
        "seed": SEED,
        "rouge1": round(avg["rouge1"], 4),
        "rouge2": round(avg["rouge2"], 4),
        "rougeL": round(avg["rougeL"], 4),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    out_path = os.path.join(RESULTS_DIR, "baseline_rouge.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== Baseline Results ===")
    print(f"ROUGE-1:  {output['rouge1']:.4f}")
    print(f"ROUGE-2:  {output['rouge2']:.4f}")
    print(f"ROUGE-L:  {output['rougeL']:.4f}")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
