# Text-to-SQL: Fine-tuning Llama 3 8B with QLoRA

Fine-tuning `Meta-Llama-3-8B-Instruct` to turn natural-language questions plus a database schema into SQLite queries, using LLaMA-Factory. The data comes from [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context).

## Results
| Model | Exact match | Executable | BLEU | Perplexity |
|---|---|---|---|---|
| Llama 3 8B Instruct (base) | _todo_ | _todo_ | _todo_ | _todo_ |
| + QLoRA fine-tune | _todo_ | _todo_ | _todo_ | _todo_ |

## Data pipeline
`src/preprocess.py` runs: load → clean (unicode/whitespace) → **validate** (every gold query must execute against its own schema in SQLite) → dedup (drops conflicting answers) → token-length filter → train/val/test split → subsample + augment train only.
Augmentation (`src/augment.py`) only uses transforms that keep the SQL correct: shuffling column order, shuffling table order and paraphrasing the instruction.
Counts for each stage are saved to `data/processed/pipeline_stats.json`.

## Layout
```
src/sql_utils.py     prompt format, SQL normalize/extract/execute helpers
src/preprocess.py    data pipeline
src/augment.py       augmentation
src/evaluate.py      exact match, executable rate, BLEU, perplexity
configs/             LLaMA-Factory training configs
data/dataset_info.json   registers the dataset with LLaMA-Factory
notebooks/phase1_colab.ipynb
```

## Run
```bash
pip install -r requirements.txt
python src/preprocess.py                       # build dataset
# on a GPU machine:
python src/evaluate.py --load-4bit --out results/baseline.json
llamafactory-cli train configs/qlora_llama3_8b.yaml
python src/evaluate.py --load-4bit --adapter saves/llama3-8b-qlora --out results/finetuned.json
```
