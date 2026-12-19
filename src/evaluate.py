"""Evaluate a base or fine-tuned model on the text-to-SQL test split.

Pipeline:  load model (+ optional LoRA adapter) -> generate SQL for N test questions
           -> extract SQL from each response -> score -> save JSON with metrics + samples

Metrics:
  - exact_match        : normalized prediction == normalized gold (case-insensitive)
  - exact_match_strict : same, but string values must match case exactly
  - executable_rate    : prediction runs without error against the schema
  - bleu               : corpus BLEU (sacrebleu), partial-credit text overlap, 0-100
  - perplexity         : exp(avg loss on the gold answer tokens), teacher-forced; lower = better

Usage (GPU, e.g. Colab):
  # baseline: the untouched model
  python src/evaluate.py --model meta-llama/Meta-Llama-3-8B-Instruct \
      --load-4bit --n 500 --out results/baseline.json
  # fine-tuned: same base model + your trained LoRA adapter on top
  python src/evaluate.py --model meta-llama/Meta-Llama-3-8B-Instruct \
      --adapter saves/llama3-8b-qlora --load-4bit --n 500 --out results/finetuned.json

Always compare models on the same --data and --n, otherwise the numbers aren't comparable.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from sql_utils import executes, extract_sql, normalize_sql, normalize_sql_strict  # noqa: E402


def load_rows(path, n):
    """Read the first n rows of a JSONL file (n=0 means all). Taking the first n
    (not a random n) means every run evaluates exactly the same questions."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows[:n] if n else rows


def user_message(row):
    """Build the user turn exactly the way LLaMA-Factory builds it during training.

    For Alpaca data, LLaMA-Factory joins instruction and input with a newline. If
    evaluation used a different format (say, two newlines or no instruction), the
    fine-tuned model would see an unfamiliar prompt and score worse than it really is.
    """
    return row["instruction"] + "\n" + row["input"]


def schema_of(row):
    """Recover the CREATE TABLE text from a prompt (between the ### markers that
    sql_utils.build_input() wrote), so the executable check has a schema to run on."""
    return row["input"].split("### Schema:\n", 1)[1].split("\n\n### Question:", 1)[0]


def load_model(args):
    """Load tokenizer + model, optionally 4-bit quantized, optionally with a LoRA adapter.

    Key details:
      - padding_side="left": we generate for a batch of prompts with different lengths.
        Shorter prompts get pad tokens. Decoder models generate by appending to the END
        of the sequence, so padding must go on the LEFT; right padding would put pads
        between the prompt and the answer and wreck the output.
      - pad_token = eos_token: Llama has no dedicated pad token; reusing EOS is standard.
      - dtype: bf16 if the GPU supports it (A100, L4), else fp16 (T4).
      - 4-bit (QLoRA-style loading) via BitsAndBytesConfig:
          nf4                  -> NormalFloat4, a 4-bit format suited to bell-shaped weights
          compute_dtype        -> weights are unpacked to 16-bit just for each matmul
          double_quant         -> also compresses the per-block scale factors (~0.4GB saved)
        8B model: ~16GB in 16-bit -> ~5-6GB in 4-bit, so it fits on a free T4.
      - device_map="auto": accelerate places layers on the GPU (spilling to CPU if needed).
      - PeftModel.from_pretrained: wraps the frozen base model and plugs in your trained
        LoRA matrices (A and B) at every targeted layer. The base weights don't change.
      - model.eval(): turns off dropout so outputs are deterministic.
    """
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
    """Generate one SQL answer per row, batch_size prompts at a time.

    Steps per batch:
      1. apply_chat_template wraps each user message in Llama 3's chat format:
           <|begin_of_text|><|start_header_id|>user<|end_header_id|>\\n\\n{msg}<|eot_id|>
           <|start_header_id|>assistant<|end_header_id|>\\n\\n
         add_generation_prompt=True adds that final "assistant" header, i.e. "your turn".
         Instruct models perform much worse without their chat template.
      2. Tokenize the batch with padding (left side, see load_model).
         add_special_tokens=False because the template already added <|begin_of_text|>.
      3. model.generate with do_sample=False = GREEDY decoding: always pick the single
         most likely next token. Deterministic, so results are reproducible and two
         models are compared fairly (no luck involved).
      4. Stop tokens: Llama 3 ends a turn with <|eot_id|>, not just the generic EOS, so
         we pass both. Without <|eot_id|> the model may keep rambling until max_new_tokens.
      5. gen[:, prompt_len:] slices off the prompt so we decode only the new tokens.
    """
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
        with torch.no_grad():   # inference only: don't store activations for backprop (saves memory)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        for g in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(g, skip_special_tokens=True))
        print(f"  generated {min(i + batch_size, len(rows))}/{len(rows)}", end="\r")
    print()
    return outs


def perplexity(tok, model, rows):
    """Perplexity of the GOLD answers given the prompt ("teacher forcing").

    Instead of letting the model generate, we feed it prompt + correct answer and ask:
    at each answer token, how much probability did you give the right token?

    - labels = copy of input_ids; prompt positions set to -100. PyTorch's cross-entropy
      ignores -100, so only answer tokens are scored (same masking used in training).
    - model(..., labels=...) returns .loss = average -log(prob of correct token) over
      the answer tokens of this example.
    - We weight each example's loss by its answer length (loss * len(a_ids)), so the
      final number is a true per-token average across all examples.
    - perplexity = exp(average loss). Intuition: perplexity 2.0 means the model was,
      on average, as unsure as picking between 2 equally likely tokens. 1.0 = certain.
    """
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
    return math.exp(total_loss / max(total_tokens, 1))   # max(...,1) avoids divide-by-zero


def score(rows, generations):
    """Compute exact match (lenient + strict), executable rate and BLEU.

    Returns (predicted_sql_list, metrics_dict).
    BLEU: corpus_bleu takes a list of predictions and a list of reference lists
    ([golds] - one reference per prediction here). It measures n-gram overlap, so
    "SELECT name FROM t WHERE x = 1" vs "SELECT name FROM t WHERE x = 2" scores high
    even though the answers differ. That's why it's paired with exact match.
    """
    import sacrebleu
    preds = [extract_sql(g) for g in generations]
    golds = [r["output"] for r in rows]
    em = sum(normalize_sql(p) == normalize_sql(g) for p, g in zip(preds, golds))
    em_strict = sum(normalize_sql_strict(p) == normalize_sql_strict(g) for p, g in zip(preds, golds))
    ex = sum(executes(schema_of(r), p) for r, p in zip(rows, preds))
    bleu = sacrebleu.corpus_bleu(preds, [golds]).score
    n = len(rows)
    return preds, {"n": n, "exact_match": round(em / n, 4), "exact_match_strict": round(em_strict / n, 4),
                   "executable_rate": round(ex / n, 4), "bleu": round(bleu, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--adapter", default=None, help="path to LoRA adapter (omit for baseline)")
    p.add_argument("--data", default="data/processed/test.jsonl")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--ppl-n", type=int, default=200, help="rows for perplexity (0 = skip)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=160)   # SQL answers here are short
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

    # Save metrics AND every sample (question, gold, extracted pred, raw output).
    # Reading the samples is how you find error patterns the metrics can't show.
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics,
                   "samples": [{"question": r["input"].split("### Question:\n")[-1], "gold": r["output"],
                                "pred": pr, "raw": g} for r, pr, g in zip(rows, preds, gens)]}, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
