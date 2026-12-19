"""Data augmentation: create extra training rows by rewriting existing ones.

Why augment?
  - More varied training data -> the model generalizes instead of memorizing surface
    patterns (e.g. "the column I want is always listed first").
  - It's how 45K original rows become the 50K training set.

The golden rule: every transform must keep the gold SQL CORRECT. We never touch the
question or the answer - only things that don't change meaning:
  1. column order inside CREATE TABLE  (SQL refers to columns by name, not position)
  2. table order in a multi-table schema
  3. the wording of the instruction

Augmented rows are added to TRAIN only (preprocess.py splits first, augments after).
If an augmented copy of a test question leaked into training, test scores would be
inflated - that's called data leakage.
"""
import random

from sql_utils import INSTRUCTION_VARIANTS, build_input, parse_create


def shuffle_columns(context: str, rng: random.Random) -> str:
    """Randomly reorder the columns inside each CREATE TABLE line.

    Before: CREATE TABLE t (name VARCHAR, year INTEGER, score VARCHAR);
    After:  CREATE TABLE t (score VARCHAR, name VARCHAR, year INTEGER);

    Teaches the model to find the right column by NAME. In this dataset the answer
    column is often listed in a predictable position; shuffling breaks that shortcut.
    Lines parse_create() can't split safely are kept as-is.
    """
    out = []
    for stmt in context.split("\n"):          # clean_schema() put one table per line
        parsed = parse_create(stmt)
        if parsed is None:
            out.append(stmt)
            continue
        name, cols = parsed
        cols = cols[:]                         # copy, so we don't mutate parse_create's list
        rng.shuffle(cols)
        out.append(f"CREATE TABLE {name} ({', '.join(cols)});")
    return "\n".join(out)


def shuffle_tables(context: str, rng: random.Random) -> str:
    """Randomly reorder the CREATE TABLE lines (only meaningful with 2+ tables)."""
    stmts = context.split("\n")
    rng.shuffle(stmts)
    return "\n".join(stmts)


def augment_row(row: dict, rng: random.Random) -> dict:
    """Turn one cleaned row into one augmented Alpaca-format training record.

    Input:  {"question": ..., "context": "CREATE TABLE ...", "answer": "SELECT ..."}
    Output: {"instruction": <random paraphrase>, "input": <prompt with shuffled schema>,
             "output": <unchanged SQL>, "meta": {"source": "augmented"}}

    `rng` is a seeded random.Random passed in from preprocess.py, so the "random"
    choices are identical on every run (reproducibility). Never use the global
    random module here, or two runs would produce different datasets.

    The "meta" field isn't used by training (LLaMA-Factory ignores unknown keys); it lets
    you count or filter augmented rows later.
    """
    ctx = shuffle_columns(row["context"], rng)
    if ctx.count("\n") >= 1:                   # at least 2 lines = at least 2 tables
        ctx = shuffle_tables(ctx, rng)
    return {
        "instruction": rng.choice(INSTRUCTION_VARIANTS),
        "input": build_input(ctx, row["question"]),
        "output": row["answer"],
        "meta": {"source": "augmented"},
    }
