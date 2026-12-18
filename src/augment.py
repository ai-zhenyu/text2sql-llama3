"""Semantics-preserving augmentation for text-to-SQL training rows.

Every transform keeps the gold SQL correct:
  1. shuffle column order inside each CREATE TABLE
  2. shuffle table order (when the schema has more than one table)
  3. swap the instruction for a paraphrase

Augmented rows are only ever added to the TRAIN split.
"""
import random

from sql_utils import INSTRUCTION_VARIANTS, build_input, parse_create


def shuffle_columns(context: str, rng: random.Random) -> str:
    out = []
    for stmt in context.split("\n"):
        parsed = parse_create(stmt)
        if parsed is None:
            out.append(stmt)
            continue
        name, cols = parsed
        cols = cols[:]
        rng.shuffle(cols)
        out.append(f"CREATE TABLE {name} ({', '.join(cols)});")
    return "\n".join(out)


def shuffle_tables(context: str, rng: random.Random) -> str:
    stmts = context.split("\n")
    rng.shuffle(stmts)
    return "\n".join(stmts)


def augment_row(row: dict, rng: random.Random) -> dict:
    """row has keys question, context, answer. Returns an Alpaca-format record."""
    ctx = shuffle_columns(row["context"], rng)
    if ctx.count("\n") >= 1:
        ctx = shuffle_tables(ctx, rng)
    return {
        "instruction": rng.choice(INSTRUCTION_VARIANTS),
        "input": build_input(ctx, row["question"]),
        "output": row["answer"],
        "meta": {"source": "augmented"},
    }
