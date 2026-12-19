"""Data pipeline: raw b-mc2/sql-create-context -> clean Alpaca-format JSONL splits.

Run once before training. Produces in data/processed/:
  train.jsonl           50,000 rows (45K original + 5K augmented)
  val.jsonl             ~3.8K rows, used DURING training to watch for overfitting
  test.jsonl            ~3.8K rows, used only by evaluate.py, never seen in training
  pipeline_stats.json   row counts after every stage (your evidence for the resume)

Stages, in order (order matters - see comments in main()):
  1 load -> 2 clean -> 3 validate SQL -> 4 dedup -> 5 length filter
  -> 6 split -> 7 subsample + augment train

Output format (Alpaca), one JSON object per line:
  {"instruction": "...", "input": "### Schema: ...### Question: ...", "output": "SELECT ..."}
data/dataset_info.json tells LLaMA-Factory which keys are the prompt and the answer.

Usage:
  python src/preprocess.py                            # download from Hugging Face
  python src/preprocess.py --input-jsonl raw.jsonl    # or use a local file
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

# Make "from sql_utils import ..." work no matter which folder you run the script from.
sys.path.insert(0, os.path.dirname(__file__))
from augment import augment_row  # noqa: E402  (import after sys.path change)
from sql_utils import (  # noqa: E402
    INSTRUCTION, build_input, clean_schema, clean_text, executes, normalize_sql,
)


def load_raw(args):
    """Load raw rows as a list of dicts with keys question / context / answer.

    From Hugging Face, also saves a local copy to data/raw/ so later runs (and the
    broken-SQL analysis snippet) can read it without re-downloading.
    encoding="utf-8" is required on Windows, whose default (cp1252) can't handle
    characters like 'č' that appear in the data.
    """
    if args.input_jsonl:
        with open(args.input_jsonl, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    from datasets import load_dataset   # imported here so --input-jsonl works without it
    ds = load_dataset(args.hf_dataset, split="train")
    os.makedirs("data/raw", exist_ok=True)
    ds.to_json("data/raw/sql_create_context.jsonl")
    return list(ds)


def get_token_counter(name):
    """Return (count_fn, description) where count_fn(text) -> number of tokens.

    Why count tokens, not characters? The model's length limit (cutoff_len in the
    training config) is in TOKENS - word pieces from the model's own tokenizer. Using
    Llama 3's real tokenizer gives exact counts. If it can't load (no HF login, no
    access yet), fall back to the rule of thumb "1 token ~ 4 characters of English".
    The description is saved in pipeline_stats.json so you know which method was used.
    """
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        print(f"[tokens] using tokenizer {name}")
        # add_special_tokens=False: count only the text, not <|begin_of_text|> etc.
        return lambda s: len(tok(s, add_special_tokens=False)["input_ids"]), name
    except Exception as e:
        print(f"[tokens] could not load {name} ({type(e).__name__}); using chars/4 estimate")
        return lambda s: len(s) // 4 + 1, "chars/4 estimate"


def to_record(row, instruction=INSTRUCTION, source="original"):
    """Convert a cleaned row to the Alpaca training format."""
    return {
        "instruction": instruction,
        "input": build_input(row["context"], row["question"]),
        "output": row["answer"],
        "meta": {"source": source},
    }


def write_jsonl(path, rows):
    """Write one JSON object per line (JSONL). ensure_ascii=False keeps characters like
    'é' readable instead of turning them into \\u00e9 escapes."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-dataset", default="b-mc2/sql-create-context")
    p.add_argument("--input-jsonl", default=None)
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--max-tokens", type=int, default=1024, help="must be <= cutoff_len in training config")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--test-frac", type=float, default=0.05)
    p.add_argument("--train-size", type=int, default=45000, help="original rows kept for train (0 = all)")
    p.add_argument("--augment-count", type=int, default=5000, help="augmented rows added to train")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # One seeded random generator for ALL randomness (shuffle, sampling, augmentation).
    # Same seed -> exactly the same dataset on your laptop and on Colab.
    rng = random.Random(args.seed)
    stats, t0 = {}, time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- 1. LOAD -----------------------------------------------------------------
    raw = load_raw(args)
    stats["1_raw"] = len(raw)
    print(f"[load] {len(raw):,} rows")

    # ---- 2. CLEAN ----------------------------------------------------------------
    # Normalize text and drop rows we can't use: missing fields, or answers that
    # aren't read-only queries (we only want SELECT / WITH ... SELECT).
    rows, dropped_empty, dropped_nonselect = [], 0, 0
    for r in raw:
        q, c, a = clean_text(r.get("question")), clean_schema(r.get("context", "")), clean_text(r.get("answer"))
        if not q or not c or not a:
            dropped_empty += 1
            continue
        if not a.upper().startswith(("SELECT", "WITH")):
            dropped_nonselect += 1
            continue
        # Strip trailing ';' so all gold answers have the same ending.
        rows.append({"question": q, "context": c, "answer": a.rstrip(";").strip()})
    stats["2_after_clean"] = len(rows)
    stats["2_dropped_empty"] = dropped_empty
    stats["2_dropped_non_select"] = dropped_nonselect
    print(f"[clean] {len(rows):,} kept (empty={dropped_empty}, non-SELECT={dropped_nonselect})")

    # ---- 3. VALIDATE -------------------------------------------------------------
    # Build each row's schema in SQLite and run its gold answer. If the "correct"
    # answer itself errors, training on it would teach the model broken SQL.
    # This is the step that found and removed 1,673 bad labels.
    valid = [r for r in rows if executes(r["context"], r["answer"])]
    stats["3_after_sql_validation"] = len(valid)
    stats["3_dropped_invalid_sql"] = len(rows) - len(valid)
    print(f"[validate] {len(valid):,} kept, {len(rows) - len(valid):,} gold queries failed to execute")

    # ---- 4. DEDUP ----------------------------------------------------------------
    # Group rows by (question, schema), case-insensitive. The md5 hash is just a
    # compact dictionary key for that pair.
    #  - Group of identical answers -> keep one copy (duplicates waste compute and,
    #    worse, a duplicate split across train and test leaks the answer).
    #  - Group whose answers DISAGREE -> drop the whole group: we can't tell which
    #    label is right, and contradictory labels confuse training.
    groups = {}
    for r in valid:
        key = hashlib.md5((r["question"].lower() + "||" + r["context"].lower()).encode()).hexdigest()
        groups.setdefault(key, []).append(r)
    deduped, conflicts, dup_rows, conflict_rows = [], 0, 0, 0
    for g in groups.values():
        if len({normalize_sql(x["answer"]) for x in g}) > 1:   # set of distinct answers
            conflicts += 1
            conflict_rows += len(g)
            continue
        deduped.append(g[0])
        dup_rows += len(g) - 1
    stats["4_after_dedup"] = len(deduped)
    stats["4_dropped_duplicates"] = dup_rows
    stats["4_dropped_conflicting_rows"] = conflict_rows
    print(f"[dedup] {len(deduped):,} unique ({conflicts} conflicting groups dropped)")

    # ---- 5. LENGTH FILTER --------------------------------------------------------
    # Training truncates anything longer than cutoff_len tokens. A truncated example
    # could lose the end of its SQL answer and teach the model to stop mid-query, so
    # drop over-long rows instead. +16 roughly covers the chat-template tokens
    # (<|start_header_id|>user<|end_header_id|> etc.) the model actually sees.
    count_tokens, tok_name = get_token_counter(args.tokenizer)
    lengths, kept = [], []
    for r in deduped:
        n = count_tokens(INSTRUCTION + "\n" + build_input(r["context"], r["question"]) + "\n" + r["answer"]) + 16
        if n <= args.max_tokens:
            kept.append(r)
            lengths.append(n)
    stats["5_after_length_filter"] = len(kept)
    stats["5_dropped_too_long"] = len(deduped) - len(kept)
    stats["5_token_counter"] = tok_name
    if lengths:
        s = sorted(lengths)
        # p50 = median, p95 = 95% of examples are this length or shorter.
        stats["5_token_len"] = {"mean": round(sum(s) / len(s), 1), "p50": s[len(s) // 2],
                                "p95": s[int(len(s) * 0.95)], "max": s[-1]}
    print(f"[length] {len(kept):,} <= {args.max_tokens} tokens; dist={stats.get('5_token_len')}")

    # ---- 6. SPLIT ----------------------------------------------------------------
    # Shuffle, then slice: [test | val | train_pool]. The split happens BEFORE
    # augmentation so no augmented copy of a test question can end up in training.
    rng.shuffle(kept)
    n_test = int(len(kept) * args.test_frac)
    n_val = int(len(kept) * args.val_frac)
    test, val, train_pool = kept[:n_test], kept[n_test:n_test + n_val], kept[n_test + n_val:]

    # ---- 7. SUBSAMPLE + AUGMENT TRAIN --------------------------------------------
    # Take 45K originals, pick 5K of them at random, create one augmented variant of
    # each, and combine into 50K. Shuffle so augmented rows are spread through
    # training instead of all arriving at the end.
    train_orig = train_pool[:args.train_size] if args.train_size else train_pool
    aug_n = min(args.augment_count, len(train_orig))
    augmented = [augment_row(r, rng) for r in rng.sample(train_orig, aug_n)]
    train = [to_record(r) for r in train_orig] + augmented
    rng.shuffle(train)

    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out_dir, "val.jsonl"), [to_record(r) for r in val])
    write_jsonl(os.path.join(args.out_dir, "test.jsonl"), [to_record(r) for r in test])

    stats["6_split"] = {"train_original": len(train_orig), "train_augmented": len(augmented),
                        "train_total": len(train), "val": len(val), "test": len(test)}
    stats["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out_dir, "pipeline_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[split] {stats['6_split']}")
    print(f"[done] wrote {args.out_dir}/ in {stats['seconds']}s")


if __name__ == "__main__":   # run main() only when executed directly, not when imported
    main()
