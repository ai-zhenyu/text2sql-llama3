"""Evaluate a (base or fine-tuned) model on the text-to-SQL test split.

Metrics:
  - exact_match     : normalized predicted SQL == normalized gold SQL
  - executable_rate : predicted SQL runs without error against the schema
  - bleu            : corpus BLEU (sacrebleu) between predicted and gold SQL
  - perplexity      : exp(mean loss on gold answer tokens), teacher-forced

Usage (GPU, e.g. Colab):
  python src/evaluate.py --model meta-llama/Meta-Llama-3-8B-Instruct \
      --load-4bit --n 500 --out results/baseline.json
  python src/evaluate.py --model meta-llama/Meta-Llama-3-8B-Instruct \
      --adapter saves/llama3-8b-qlora --load-4bit --n 500 --out results/finetuned.json
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from sql_utils import executes, extract_sql, normalize_sql  # noqa: E402


def load_rows(path, n):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows[:n] if n else rows


def user_message(row):
    # Must match how LLaMA-Factory builds the prompt for Alpaca data: instruction + "\n" + input
    return row["instruction"] + "\n" + row["input"]


def schema_of(row):
    return row["input"].split("### Schema:\n", 1)[1].split("\n\n### Question:", 1)[0]


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    kw = {"torch_dtype": dtype, "device_map": "auto"}
    if args.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    return tok, model


def generate(tok, model, rows, batch_size, max_new_tokens):
    import torch
    stop_ids = [tok.eos_token_id]
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        stop_ids.append(eot)
    outs = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": user_message(r)}],
                                           tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        for g in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(g, skip_special_tokens=True))
        print(f"  generated {min(i + batch_size, len(rows))}/{len(rows)}", end="\r")
    print()
    return outs


def perplexity(tok, model, rows):
    import torch
    total_loss, total_tokens = 0.0, 0
    for r in rows:
        prompt = tok.apply_chat_template([{"role": "user", "content": user_message(r)}],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["output"] + "<|eot_id|>", add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + a_ids], device=model.device)
        labels = ids.clone()
        labels[:, :len(p_ids)] = -100  # score only the answer tokens
        with torch.no_grad():
            loss = model(input_ids=ids, labels=labels).loss.item()
        total_loss += loss * len(a_ids)
        total_tokens += len(a_ids)
    return math.exp(total_loss / max(total_tokens, 1))


def score(rows, generations):
    import sacrebleu
    preds = [extract_sql(g) for g in generations]
    golds = [r["output"] for r in rows]
    em = sum(normalize_sql(p) == normalize_sql(g) for p, g in zip(preds, golds))
    ex = sum(executes(schema_of(r), p) for r, p in zip(rows, preds))
    bleu = sacrebleu.corpus_bleu(preds, [golds]).score
    n = len(rows)
    return preds, {"n": n, "exact_match": round(em / n, 4),
                   "executable_rate": round(ex / n, 4), "bleu": round(bleu, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--adapter", default=None, help="path to LoRA adapter (omit for baseline)")
    p.add_argument("--data", default="data/processed/test.jsonl")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--ppl-n", type=int, default=200, help="rows for perplexity (0 = skip)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--out", default="results/baseline.json")
    args = p.parse_args()

    rows = load_rows(args.data, args.n)
    t0 = time.time()
    tok, model = load_model(args)
    gens = generate(tok, model, rows, args.batch_size, args.max_new_tokens)
    preds, metrics = score(rows, gens)
    if args.ppl_n:
        metrics["perplexity"] = round(perplexity(tok, model, rows[:args.ppl_n]), 3)
    metrics.update({"model": args.model, "adapter": args.adapter, "seconds": round(time.time() - t0, 1)})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics,
                   "samples": [{"question": r["input"].split("### Question:\n")[-1], "gold": r["output"],
                                "pred": pr, "raw": g} for r, pr, g in zip(rows, preds, gens)]}, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
