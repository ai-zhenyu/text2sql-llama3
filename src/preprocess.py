"""Data pipeline: raw b-mc2/sql-create-context -> clean Alpaca JSONL splits.

Stages (counts for each are written to data/processed/pipeline_stats.json):
  load -> clean -> SQL validation (execute against schema) -> dedup
  -> token-length filter -> train/val/test split -> subsample + augment train

Usage:
  python src/preprocess.py                       # download from Hugging Face
  python src/preprocess.py --input-jsonl raw.jsonl   # or use a local file
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from augment import augment_row  # noqa: E402
from sql_utils import (  # noqa: E402
    INSTRUCTION, build_input, clean_schema, clean_text, executes, normalize_sql,
)


def load_raw(args):
    if args.input_jsonl:
        with open(args.input_jsonl, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    from datasets import load_dataset
    ds = load_dataset(args.hf_dataset, split="train")
    os.makedirs("data/raw", exist_ok=True)
    ds.to_json("data/raw/sql_create_context.jsonl")
    return list(ds)


def get_token_counter(name):
    """Count tokens with the Llama 3 tokenizer; fall back to a chars/4 estimate."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        print(f"[tokens] using tokenizer {name}")
        return lambda s: len(tok(s, add_special_tokens=False)["input_ids"]), name
    except Exception as e:
        print(f"[tokens] could not load {name} ({type(e).__name__}); using chars/4 estimate")
        return lambda s: len(s) // 4 + 1, "chars/4 estimate"


def to_record(row, instruction=INSTRUCTION, source="original"):
    return {
        "instruction": instruction,
        "input": build_input(row["context"], row["question"]),
        "output": row["answer"],
        "meta": {"source": source},
    }


def write_jsonl(path, rows):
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

    rng = random.Random(args.seed)
    stats, t0 = {}, time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. load
    raw = load_raw(args)
    stats["1_raw"] = len(raw)
    print(f"[load] {len(raw):,} rows")

    # 2. clean
    rows, dropped_empty, dropped_nonselect = [], 0, 0
    for r in raw:
        q, c, a = clean_text(r.get("question")), clean_schema(r.get("context", "")), clean_text(r.get("answer"))
        if not q or not c or not a:
            dropped_empty += 1
            continue
        if not a.upper().startswith(("SELECT", "WITH")):
            dropped_nonselect += 1
            continue
        rows.append({"question": q, "context": c, "answer": a.rstrip(";").strip()})
    stats["2_after_clean"] = len(rows)
    stats["2_dropped_empty"] = dropped_empty
    stats["2_dropped_non_select"] = dropped_nonselect
    print(f"[clean] {len(rows):,} kept (empty={dropped_empty}, non-SELECT={dropped_nonselect})")

    # 3. validate: gold SQL must execute against its own schema
    valid = [r for r in rows if executes(r["context"], r["answer"])]
    stats["3_after_sql_validation"] = len(valid)
    stats["3_dropped_invalid_sql"] = len(rows) - len(valid)
    print(f"[validate] {len(valid):,} kept, {len(rows) - len(valid):,} gold queries failed to execute")

    # 4. dedup on (normalized question, schema); drop keys with conflicting answers
    groups = {}
    for r in valid:
        key = hashlib.md5((r["question"].lower() + "||" + r["context"].lower()).encode()).hexdigest()
        groups.setdefault(key, []).append(r)
    deduped, conflicts, dup_rows, conflict_rows = [], 0, 0, 0
    for g in groups.values():
        if len({normalize_sql(x["answer"]) for x in g}) > 1:
            conflicts += 1
            conflict_rows += len(g)
            continue
        deduped.append(g[0])
        dup_rows += len(g) - 1
    stats["4_after_dedup"] = len(deduped)
    stats["4_dropped_duplicates"] = dup_rows
    stats["4_dropped_conflicting_rows"] = conflict_rows
    print(f"[dedup] {len(deduped):,} unique ({conflicts} conflicting groups dropped)")

    # 5. token-length filter (prompt + answer, roughly as the model sees it)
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
        stats["5_token_len"] = {"mean": round(sum(s) / len(s), 1), "p50": s[len(s) // 2],
                                "p95": s[int(len(s) * 0.95)], "max": s[-1]}
    print(f"[length] {len(kept):,} <= {args.max_tokens} tokens; dist={stats.get('5_token_len')}")

    # 6. split (before augmentation, so no augmented copy of a test row reaches train)
    rng.shuffle(kept)
    n_test = int(len(kept) * args.test_frac)
    n_val = int(len(kept) * args.val_frac)
    test, val, train_pool = kept[:n_test], kept[n_test:n_test + n_val], kept[n_test + n_val:]

    # 7. subsample + augment train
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


if __name__ == "__main__":
    main()
