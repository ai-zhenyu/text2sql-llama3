"""Shared helpers for SQL cleaning, normalization, extraction and execution checks."""
import re
import sqlite3
import unicodedata

# Fixed instruction used for every val/test example and most train examples.
INSTRUCTION = (
    "You are a text-to-SQL assistant. Given the database schema and a question, "
    "write a single SQLite query that answers the question. Return only the SQL."
)

# Paraphrased instructions, used only for augmented TRAIN examples.
INSTRUCTION_VARIANTS = [
    "Translate the question into a SQLite query using the schema below. Output only the SQL.",
    "Using the given tables, write one SQL query that answers the user's question. Respond with SQL only.",
    "Convert the natural-language question to SQL for the provided schema. Do not explain; return the query.",
    "Write a SQLite SELECT statement that answers the question, based on the schema. Reply with only the query.",
]


def build_input(context: str, question: str) -> str:
    return f"### Schema:\n{context}\n\n### Question:\n{question}"


def clean_text(s: str) -> str:
    """Unicode-normalize, strip control chars, collapse whitespace."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = "".join(ch for ch in s if ch == "\n" or unicodedata.category(ch)[0] != "C")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def clean_schema(context: str) -> str:
    """One CREATE TABLE statement per line, each ending in a semicolon."""
    context = clean_text(context)
    stmts = [x.strip() for x in context.split(";") if x.strip()]
    return "\n".join(s + ";" for s in stmts)


def normalize_sql(sql: str) -> str:
    """Canonical form used for exact-match scoring and de-duplication."""
    sql = clean_text(sql).strip().rstrip(";").strip()
    sql = sql.replace('"', "'")
    sql = re.sub(r"\s+", " ", sql)
    sql = re.sub(r"\s*([(),=<>])\s*", r"\1", sql)
    return sql.lower()


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model generation (handles code fences / chatter)."""
    if text is None:
        return ""
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1)
    m = re.search(r"\b(SELECT|WITH)\b", text, flags=re.I)
    if m:
        text = text[m.start():]
    text = text.split(";")[0]
    return text.strip().split("\n\n")[0].strip()


def executes(context: str, sql: str) -> bool:
    """True if `sql` runs without error against an empty DB built from `context`."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(context)
        conn.execute(sql)
        return True
    except Exception:
        return False
    finally:
        conn.close()


_CREATE_RE = re.compile(r"CREATE TABLE\s+(\S+)\s*\((.*)\)\s*;?\s*$", flags=re.I | re.S)


def parse_create(stmt: str):
    """Return (table_name, [column_defs]) or None if it can't be parsed safely."""
    m = _CREATE_RE.match(stmt.strip())
    if not m:
        return None
    name, body = m.group(1), m.group(2)
    if "(" in body:  # e.g. DECIMAL(10,2): splitting on commas would be unsafe
        return None
    cols = [c.strip() for c in body.split(",") if c.strip()]
    return name, cols
