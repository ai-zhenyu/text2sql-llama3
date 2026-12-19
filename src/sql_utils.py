"""Shared helpers used by every other script.

This file has no "main" - it's a toolbox imported by preprocess.py, augment.py and
evaluate.py. Keeping these helpers in one place guarantees that the prompt format and
the SQL scoring rules are IDENTICAL during data prep, training and evaluation.
(A mismatch between training-time and eval-time prompts is a classic, silent bug.)

Contents:
  - INSTRUCTION / INSTRUCTION_VARIANTS : the task description given to the model
  - build_input()                      : formats schema + question into the prompt body
  - clean_text() / clean_schema()      : text cleanup used by the data pipeline
  - normalize_sql() / _strict()        : canonical SQL forms used for exact-match scoring
  - extract_sql()                      : pulls the SQL out of a chatty model response
  - executes()                         : runs a query against an empty SQLite DB
  - parse_create()                     : splits a CREATE TABLE into name + columns
"""
import re
import sqlite3
import unicodedata

# ---------------------------------------------------------------------------
# Prompt text
# ---------------------------------------------------------------------------

# The fixed instruction for every val/test row and for the 45K original train rows.
# Evaluation always uses this exact string, so scores are comparable across models.
INSTRUCTION = (
    "You are a text-to-SQL assistant. Given the database schema and a question, "
    "write a single SQLite query that answers the question. Return only the SQL."
)

# Paraphrased instructions, used ONLY on the 5K augmented train rows (see augment.py).
# Seeing several phrasings makes the model robust to how the task is worded, instead of
# memorizing one magic sentence. They never appear in val/test.
INSTRUCTION_VARIANTS = [
    "Translate the question into a SQLite query using the schema below. Output only the SQL.",
    "Using the given tables, write one SQL query that answers the user's question. Respond with SQL only.",
    "Convert the natural-language question to SQL for the provided schema. Do not explain; return the query.",
    "Write a SQLite SELECT statement that answers the question, based on the schema. Reply with only the query.",
]


def build_input(context: str, question: str) -> str:
    """Format the prompt body the model sees (after the instruction).

    Example output:
        ### Schema:
        CREATE TABLE head (age INTEGER);

        ### Question:
        How many heads are older than 56?

    The "### Schema:" / "### Question:" markers give the model clear section boundaries.
    evaluate.py's schema_of() relies on these exact markers to recover the schema,
    so if you change the format here, change it there too.
    """
    return f"### Schema:\n{context}\n\n### Question:\n{question}"


# ---------------------------------------------------------------------------
# Text cleaning (used by preprocess.py)
# ---------------------------------------------------------------------------

def clean_text(s: str) -> str:
    """Normalize a piece of text so visually identical strings are byte-identical.

    Steps:
      1. NFKC unicode normalization: converts "compatibility" characters to their
         standard form, e.g. full-width 'Ｗ' -> 'W', non-breaking space -> space.
         Without this, two questions that look the same could escape de-duplication.
      2. Remove control/invisible characters (unicode category "C*"), e.g. zero-width
         spaces (\\u200b) that sneak in from web-scraped data. Newlines are kept.
      3. Collapse runs of spaces/tabs into one space and strip the ends.
    """
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    # unicodedata.category() returns codes like "Lu" (uppercase letter), "Cc" (control).
    # Any category starting with "C" is a control/format/unassigned char -> drop it.
    s = "".join(ch for ch in s if ch == "\n" or unicodedata.category(ch)[0] != "C")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def clean_schema(context: str) -> str:
    """Put each CREATE TABLE statement on its own line, each ending in ';'.

    Raw data looks like:  "CREATE TABLE a (x INT); CREATE TABLE b (y INT)"
    Output:               "CREATE TABLE a (x INT);\\nCREATE TABLE b (y INT);"

    One-statement-per-line matters because augment.py shuffles tables by shuffling lines,
    and sqlite3.executescript() needs the semicolons to run several statements.
    """
    context = clean_text(context)
    stmts = [x.strip() for x in context.split(";") if x.strip()]
    return "\n".join(s + ";" for s in stmts)


# ---------------------------------------------------------------------------
# SQL normalization (used for scoring and de-duplication)
# ---------------------------------------------------------------------------
# Two queries can mean the same thing but differ in formatting:
#     SELECT name FROM t WHERE year = 1990;
#     select name\nfrom t where year=1990
# Exact-match scoring would wrongly call these different. Normalizing both sides to a
# canonical string first makes the comparison about content, not whitespace.

def normalize_sql(sql: str) -> str:
    """LENIENT canonical form: ignores case everywhere (including string values),
    whitespace, quote style and a trailing semicolon. Used for the `exact_match` metric
    and for detecting conflicting duplicate labels in preprocess.py.
    """
    sql = clean_text(sql).strip().rstrip(";").strip()
    sql = sql.replace('"', "'")                     # "abc" and 'abc' treated the same
    sql = re.sub(r"\s+", " ", sql)                  # any whitespace run -> one space
    sql = re.sub(r"\s*([(),=<>])\s*", r"\1", sql)   # remove spaces around ( ) , = < >
    return sql.lower()


def normalize_sql_strict(sql: str) -> str:
    """STRICT canonical form: same as normalize_sql, but keeps the case of string
    literals. SQLite's = is case-sensitive, so 'David Toms' and 'david toms' match
    different rows - this version counts them as different queries.

    How it works: re.split with a capturing group keeps the quoted pieces in the list:
        "select a from t where b='Bob'"  ->  ["select a from t where b=", "'Bob'", ""]
    Then we lowercase only the pieces that are NOT quoted strings.
    """
    sql = clean_text(sql).strip().rstrip(";").strip().replace('"', "'")
    sql = re.sub(r"\s+", " ", sql)
    sql = re.sub(r"\s*([(),=<>])\s*", r"\1", sql)
    parts = re.split(r"('[^']*')", sql)
    return "".join(p if p.startswith("'") else p.lower() for p in parts)


def extract_sql(text: str) -> str:
    """Pull just the SQL query out of a model's raw response.

    Base (non-fine-tuned) models are chatty. They produce things like:
        "Sure! Here is the query:\\n```sql\\nSELECT name FROM t;\\n```\\nThis selects..."
    We want just:  "SELECT name FROM t"

    Steps, each one a fallback for a different kind of chatter:
      1. If there's a ```code fence```, keep only what's inside it.
      2. Jump to the first SELECT or WITH keyword (drops "Sure! Here is...").
      3. Cut at the first ';' (drops a second query or explanation after it).
      4. Cut at the first blank line (drops trailing prose without a semicolon).

    Without this, the base model would be scored on its politeness, not its SQL,
    and the baseline would look artificially terrible.
    """
    if text is None:
        return ""
    # re.S lets '.' match newlines (code blocks span lines); re.I = case-insensitive.
    # (?:sql|sqlite)? optionally skips a language tag after the opening fence.
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1)
    m = re.search(r"\b(SELECT|WITH)\b", text, flags=re.I)
    if m:
        text = text[m.start():]
    text = text.split(";")[0]
    return text.strip().split("\n\n")[0].strip()


# ---------------------------------------------------------------------------
# Execution check
# ---------------------------------------------------------------------------

def executes(context: str, sql: str) -> bool:
    """Return True if `sql` runs without error against the schema in `context`.

    How: create a throwaway in-memory SQLite database (":memory:" - nothing touches
    disk), run the CREATE TABLE statements to build empty tables, then run the query.
    SQLite raises an exception for syntax errors, unknown tables, unknown columns, etc.

    Used twice:
      - preprocess.py: drop training rows whose GOLD query is broken (1,673 found).
      - evaluate.py:   the `executable_rate` metric for model predictions.

    Limitation: the tables are EMPTY, so this checks validity, not correctness.
    A query that runs but returns the wrong rows still passes.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(context)   # executescript runs multiple ;-separated statements
        conn.execute(sql)
        return True
    except Exception:
        return False
    finally:
        conn.close()                  # always runs, even after return/exception


# Regex for "CREATE TABLE name (col defs)":
#   (\S+)  -> group 1: table name (no spaces)
#   (.*)   -> group 2: everything between the outer parentheses
#   re.S so it works across newlines.
_CREATE_RE = re.compile(r"CREATE TABLE\s+(\S+)\s*\((.*)\)\s*;?\s*$", flags=re.I | re.S)


def parse_create(stmt: str):
    """Split "CREATE TABLE t (a VARCHAR, b INTEGER);" into ("t", ["a VARCHAR", "b INTEGER"]).

    Returns None when the statement can't be split safely. The column list is split on
    commas, which breaks for types like DECIMAL(10,2) (the comma is inside parentheses),
    so if we see any '(' in the column body we refuse and the caller leaves the statement
    untouched. Being conservative here keeps augmentation from ever corrupting a schema.
    """
    m = _CREATE_RE.match(stmt.strip())
    if not m:
        return None
    name, body = m.group(1), m.group(2)
    if "(" in body:
        return None
    cols = [c.strip() for c in body.split(",") if c.strip()]
    return name, cols
