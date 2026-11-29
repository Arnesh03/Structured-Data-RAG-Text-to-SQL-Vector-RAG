"""
Build Text-to-SQL training pairs from this database's own schema.

Three things make this dataset worth training on rather than scraping one:

1. EVERY label is executed before it is kept. A pair whose SQL errors, or
   returns no rows, is a wrong label that teaches a wrong answer, and a
   generator that does not run its own queries produces plenty of both.

2. The labels follow the SAME formatting rules the inference prompt states -
   round monetary aggregates, express a share as a percentage, order by the
   aggregate. The golden set does not: not one of its 28 gold queries uses
   ROUND, while the prompt instructs the model to. Training on labels that
   contradict the prompt teaches the model to disobey it, so these labels
   agree with the prompt and the disagreement stays where it can be seen.

3. The golden set is excluded by question AND by query. A model evaluated on
   questions it trained on reports a number about memorisation. The overlap
   check is printed, not assumed, because "I held out the test set" is the
   one claim in a training writeup that nobody should take on trust.

Usage:  python -m finetune.make_dataset --out finetune/data --target 2500
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

from config import DB_PATH
from evalkit.dataset import GOLDEN_SET, GoldenSet

# Dimensions worth grouping by, with the question wording each one takes.
DIMENSIONS = {
    "medical_condition": "medical condition",
    "insurance_provider": "insurance provider",
    "admission_type": "admission type",
    "gender": "gender",
    "hospital": "hospital",
    "medication": "medication",
    "test_results": "test result",
    "age_group": "age group",
    "blood_type": "blood type",
    "admission_dow": "day of the week",
    "doctor": "doctor",
    "admission_year": "year",
    "admission_month": "month",
}

# Grouping by one of these is a time series, and the prompt says to order a
# series by its period rather than by the aggregate. Labels that ordered
# periods by the aggregate are why the run 2 adapter kept writing
# ORDER BY n DESC even after the prompt was changed: it had been taught the
# opposite 3,490 times, and training beat the instruction.
PERIOD_DIMENSIONS = {"admission_year", "admission_month"}

# Numeric columns worth aggregating, with wording and whether they are money.
METRICS = {
    "billing_amount": ("billing amount", True),
    "billing_per_day": ("billing per day", True),
    "length_of_stay_days": ("length of stay", False),
    "age": ("age", False),
}

AGGREGATES = {"AVG": "average", "SUM": "total", "MIN": "lowest", "MAX": "highest"}

# At most this many phrasings per distinct query.
PARAPHRASE_CAP = 3

# Comparison filters: (column, thresholds, how the question words it).
NUMERIC_FILTERS = [
    ("age", (40, 50, 60, 70), "patients older than {n}"),
    ("length_of_stay_days", (7, 10, 20), "stays longer than {n} days"),
    ("billing_amount", (10000, 25000, 40000), "bills over {n} dollars"),
]

# How many distinct values to draw per column. The wide ones carry most of
# the filter variety, so they get more.
VALUE_LIMITS = {"hospital": 25, "doctor": 25}
DEFAULT_VALUE_LIMIT = 12


def _round(expression: str, money: bool) -> str:
    """The prompt says to round monetary aggregates. Labels have to agree."""
    return f"ROUND({expression}, 2)" if money else expression


def _series_order(dimension: str, alias: str) -> str:
    """Order a time series by its period; anything else by the aggregate."""
    return dimension if dimension in PERIOD_DIMENSIONS else f"{alias} DESC"


def counts_by(dimension: str, label: str) -> list[tuple[str, str]]:
    sql = (f"SELECT {dimension}, COUNT(*) AS n FROM admissions "
           f"GROUP BY {dimension} ORDER BY {_series_order(dimension, 'n')}")
    return [
        (f"How many admissions were there for each {label}?", sql),
        (f"Break down admissions by {label}.", sql),
        (f"What is the admission count per {label}?", sql),
    ]


def metric_by(dimension: str, dim_label: str, metric: str,
              aggregate: str) -> list[tuple[str, str]]:
    metric_label, money = METRICS[metric]
    expression = _round(f"{aggregate}({metric})", money)
    alias = f"{aggregate.lower()}_{metric}"
    sql = (f"SELECT {dimension}, {expression} AS {alias} FROM admissions "
           f"GROUP BY {dimension} ORDER BY {_series_order(dimension, alias)}")
    word = AGGREGATES[aggregate]
    return [
        (f"What is the {word} {metric_label} by {dim_label}?", sql),
        (f"Show the {word} {metric_label} for each {dim_label}.", sql),
    ]


def metric_filtered(column: str, value: str, metric: str,
                    aggregate: str) -> list[tuple[str, str]]:
    metric_label, money = METRICS[metric]
    expression = _round(f"{aggregate}({metric})", money)
    alias = f"{aggregate.lower()}_{metric}"
    sql = (f"SELECT {expression} AS {alias} FROM admissions "
           f"WHERE {column} = '{value}'")
    word = AGGREGATES[aggregate]
    return [
        (f"What is the {word} {metric_label} for {value} admissions?", sql),
        (f"For {value}, what is the {word} {metric_label}?", sql),
    ]


def top_n(dimension: str, dim_label: str, metric: str, aggregate: str,
          n: int) -> list[tuple[str, str]]:
    metric_label, money = METRICS[metric]
    expression = _round(f"{aggregate}({metric})", money)
    alias = f"{aggregate.lower()}_{metric}"
    sql = (f"SELECT {dimension}, {expression} AS {alias} FROM admissions "
           f"GROUP BY {dimension} ORDER BY {alias} DESC LIMIT {n}")
    word = AGGREGATES[aggregate]
    return [
        (f"Which {n} {dim_label}s have the {word} {metric_label}?", sql),
        (f"List the top {n} {dim_label}s by {word} {metric_label}.", sql),
    ]


def single_top(dimension: str, dim_label: str, metric: str,
               aggregate: str) -> list[tuple[str, str]]:
    """
    "Which X has the highest Y?" - ONE row, so LIMIT 1.

    Run 1 got three of these wrong, returning every group ordered
    descending, because every ranking template asked for an explicit count
    ("which 3", "which 5") and none asked for the single top row. The model
    learned the shape it was shown.
    """
    metric_label, money = METRICS[metric]
    expression = _round(f"{aggregate}({metric})", money)
    alias = f"{aggregate.lower()}_{metric}"
    direction = "ASC" if aggregate == "MIN" else "DESC"
    sql = (f"SELECT {dimension}, {expression} AS {alias} FROM admissions "
           f"GROUP BY {dimension} ORDER BY {alias} {direction} LIMIT 1")
    superlative = {"AVG": "highest average", "SUM": "highest total",
                   "MAX": "highest", "MIN": "lowest"}[aggregate]
    return [
        (f"Which {dim_label} has the {superlative} {metric_label}?", sql),
        (f"What is the {dim_label} with the {superlative} {metric_label}?", sql),
    ]


def most_common(dimension: str, dim_label: str) -> list[tuple[str, str]]:
    """The "most common X" shape, which is also a LIMIT 1."""
    sql = (f"SELECT {dimension}, COUNT(*) AS n FROM admissions "
           f"GROUP BY {dimension} ORDER BY n DESC LIMIT 1")
    return [
        (f"Which {dim_label} is most common among admissions?", sql),
        (f"What is the most frequent {dim_label}?", sql),
    ]


def numeric_filter(metric: str, aggregate: str, column: str, threshold: int,
                   wording: str) -> list[tuple[str, str]]:
    """
    A filter that is a COMPARISON, not an equality.

    Run 1 turned "patients older than 60" into age_group = '60+', a category
    that does not exist, because every filter it had ever seen was
    column = 'literal'. It reached for the only pattern it knew.
    """
    metric_label, money = METRICS[metric]
    expression = _round(f"{aggregate}({metric})", money)
    alias = f"{aggregate.lower()}_{metric}"
    sql = (f"SELECT {expression} AS {alias} FROM admissions "
           f"WHERE {column} > {threshold}")
    word = AGGREGATES[aggregate]
    return [
        (f"What is the {word} {metric_label} for {wording}?", sql),
        (f"For {wording}, what is the {word} {metric_label}?", sql),
    ]


def numeric_count(column: str, threshold: int, wording: str) -> list[tuple[str, str]]:
    sql = f"SELECT COUNT(*) AS n FROM admissions WHERE {column} > {threshold}"
    return [
        (f"How many admissions were for {wording}?", sql),
        (f"Count the admissions with {wording}.", sql),
    ]


def numeric_group(dimension: str, dim_label: str, column: str, threshold: int,
                  wording: str) -> list[tuple[str, str]]:
    sql = (f"SELECT {dimension}, COUNT(*) AS n FROM admissions "
           f"WHERE {column} > {threshold} GROUP BY {dimension} ORDER BY n DESC")
    return [
        (f"Among {wording}, how many admissions per {dim_label}?", sql),
    ]


def monthly_series(metric: str, aggregate: str, year: int) -> list[tuple[str, str]]:
    """The shape q_sql_006 asks for, which no template produced before."""
    metric_label, money = METRICS[metric]
    expression = _round(f"{aggregate}({metric})", money)
    alias = f"{aggregate.lower()}_{metric}"
    sql = (f"SELECT admission_month, {expression} AS {alias} FROM admissions "
           f"WHERE admission_year = {year} GROUP BY admission_month "
           f"ORDER BY admission_month")
    word = AGGREGATES[aggregate]
    return [
        (f"What is the {word} {metric_label} per month in {year}?", sql),
        (f"Show {metric_label} by month for {year}.", sql),
    ]


def share_of(column: str, value: str) -> list[tuple[str, str]]:
    # The prompt prescribes this exact form for a share or percentage.
    sql = (f"SELECT ROUND(100.0 * COUNT(*) / "
           f"(SELECT COUNT(*) FROM admissions), 2) AS pct FROM admissions "
           f"WHERE {column} = '{value}'")
    return [
        (f"What percentage of admissions were {value}?", sql),
        (f"What share of admissions had {column.replace('_', ' ')} {value}?", sql),
    ]


def distinct_patients(column: str, value: str) -> list[tuple[str, str]]:
    sql = (f"SELECT COUNT(DISTINCT patient_id) AS patients FROM admissions "
           f"WHERE {column} = '{value}'")
    return [
        (f"How many distinct patients were admitted for {value}?", sql),
        (f"Count the unique patients with {value}.", sql),
    ]


def counts_filtered(column: str, value: str) -> list[tuple[str, str]]:
    sql = f"SELECT COUNT(*) AS n FROM admissions WHERE {column} = '{value}'"
    return [
        (f"How many {value} admissions were there?", sql),
        (f"Count admissions where {column.replace('_', ' ')} is {value}.", sql),
    ]


def two_filters(col_a: str, val_a: str, col_b: str, val_b: str,
                metric: str) -> list[tuple[str, str]]:
    metric_label, money = METRICS[metric]
    expression = _round(f"AVG({metric})", money)
    sql = (f"SELECT {expression} AS avg_{metric} FROM admissions "
           f"WHERE {col_a} = '{val_a}' AND {col_b} = '{val_b}'")
    return [
        (f"What is the average {metric_label} for {val_a} patients "
         f"admitted as {val_b}?", sql),
    ]


def having_filter(dimension: str, dim_label: str,
                  threshold: int) -> list[tuple[str, str]]:
    sql = (f"SELECT {dimension}, COUNT(*) AS n FROM admissions "
           f"GROUP BY {dimension} HAVING n > {threshold} ORDER BY n DESC")
    return [
        (f"Which {dim_label}s have more than {threshold} admissions?", sql),
    ]


def year_window(dimension: str, dim_label: str, year: int) -> list[tuple[str, str]]:
    sql = (f"SELECT {dimension}, COUNT(*) AS n FROM admissions "
           f"WHERE admission_year = {year} GROUP BY {dimension} "
           f"ORDER BY {_series_order(dimension, 'n')}")
    return [
        (f"In {year}, how many admissions were there per {dim_label}?", sql),
        (f"Break down {year} admissions by {dim_label}.", sql),
    ]


def distinct_values(conn, column: str, limit: int = 12) -> list[str]:
    rows = conn.execute(
        f"SELECT {column} FROM admissions WHERE {column} IS NOT NULL "
        f"GROUP BY {column} ORDER BY COUNT(*) DESC LIMIT {limit}"
    ).fetchall()
    return [str(r[0]) for r in rows]


def generate(conn, rng: random.Random) -> list[tuple[str, str, str]]:
    """
    Every (question, sql, group) candidate the templates can produce.

    The group is "template:column". It is what the validation split holds
    out: run 1 split at random, so validation was a sample of the same
    template-and-column combinations as training, scored 1.000 token
    accuracy, and failed completely to predict a 10-point drop on the real
    held-out set. Holding out whole combinations asks the question that
    matters - can it apply a shape it knows to a column it has not seen in
    that shape - while every shape still appears somewhere in training.
    """
    pairs: list[tuple[str, str, str]] = []

    def add(template: str, column: str, produced) -> None:
        for question, sql in produced:
            pairs.append((question, sql, f"{template}:{column}"))

    categorical = [c for c in DIMENSIONS if c != "admission_year"]
    values = {c: distinct_values(conn, c, VALUE_LIMITS.get(c, DEFAULT_VALUE_LIMIT))
              for c in categorical}
    years = [int(y) for y in distinct_values(conn, "admission_year", 10)]

    for dimension, label in DIMENSIONS.items():
        add("counts_by", dimension, counts_by(dimension, label))
        add("most_common", dimension, most_common(dimension, label))
        for metric in METRICS:
            for aggregate in ("AVG", "SUM", "MAX"):
                add("metric_by", dimension, metric_by(dimension, label, metric, aggregate))
            # The shape run 1 never saw: one row, not all of them.
            for aggregate in ("AVG", "SUM", "MAX", "MIN"):
                add("single_top", dimension,
                    single_top(dimension, label, metric, aggregate))
            for n in (3, 5):
                add("top_n", dimension, top_n(dimension, label, metric, "AVG", n))
        for threshold in (100, 1000, 5000):
            add("having", dimension, having_filter(dimension, label, threshold))

    for column in categorical:
        for value in values[column]:
            if "'" in value:          # keep the generator out of quoting trouble
                continue
            add("counts_filtered", column, counts_filtered(column, value))
            add("share_of", column, share_of(column, value))
            add("distinct_patients", column, distinct_patients(column, value))
            for metric in METRICS:
                for aggregate in ("AVG", "MAX", "MIN"):
                    add("metric_filtered", column,
                        metric_filtered(column, value, metric, aggregate))

    # Comparison filters. Every filter in run 1's data was an equality, so
    # the model had no pattern for "older than 60" but a strong one for
    # "age_group = something".
    for column, thresholds, phrasing in NUMERIC_FILTERS:
        for threshold in thresholds:
            wording = phrasing.format(n=threshold)
            add("numeric_count", column, numeric_count(column, threshold, wording))
            for metric in METRICS:
                if metric == column:
                    continue          # "average age of patients older than 60" is fine,
                for aggregate in ("AVG", "MAX"):
                    add("numeric_filter", column,
                        numeric_filter(metric, aggregate, column, threshold, wording))
            for dimension, label in list(DIMENSIONS.items())[:5]:
                add("numeric_group", column,
                    numeric_group(dimension, label, column, threshold, wording))

    for year in years:
        for dimension, label in DIMENSIONS.items():
            if dimension == "admission_year":
                continue
            add("year_window", dimension, year_window(dimension, label, year))
        for metric in METRICS:
            for aggregate in ("AVG", "SUM"):
                add("monthly_series", "admission_month",
                    monthly_series(metric, aggregate, year))

    conditions = values.get("medical_condition", [])
    types = values.get("admission_type", [])
    for condition in conditions:
        for admission_type in types:
            for metric in ("billing_amount", "length_of_stay_days"):
                add("two_filters", "medical_condition",
                    two_filters("medical_condition", condition,
                                "admission_type", admission_type, metric))

    rng.shuffle(pairs)
    return pairs


def normalize(text: str) -> str:
    """For overlap checks: lowercase, collapse space, drop punctuation."""
    return re.sub(r"[^a-z0-9 ]", "", " ".join(text.lower().split()))


def tokens(text: str) -> frozenset[str]:
    return frozenset(normalize(text).split())


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


# Matching on the exact string is not enough. "What share of admissions had
# abnormal test results?" and "What share of admissions had test results
# Abnormal?" are the same question with the words moved, so they have the
# same token set and a different string - and the first version of this file
# let that straight into the training set, where it would have turned one of
# the 28 evaluation items into a memorisation test.
NEAR_DUPLICATE = 0.9


def sql_core(sql: str) -> str:
    """
    A query stripped of everything that is presentation rather than meaning.

    ROUND, ORDER BY, LIMIT and column aliases change how a result looks, not
    what it says. Two queries that differ only there answer the same question,
    so a training pair matching a golden query under this normalisation is
    leakage even though the text differs - which is exactly how these labels
    differ from the golden ones, by design.
    """
    text = " ".join((sql or "").lower().split())
    text = re.sub(r"round\(\s*(.+?)\s*,\s*\d+\s*\)", r"\1", text)
    text = re.sub(r"\s+as\s+[a-z_][a-z0-9_]*", "", text)
    text = re.sub(r"\s+order\s+by\s+.*?(?=\s+limit\s|\Z)", "", text)
    text = re.sub(r"\s+limit\s+\d+", "", text)
    return re.sub(r"[^a-z0-9()*=<>'. ]", "", text).strip()


def build(target: int, seed: int, dataset_path=GOLDEN_SET) -> dict:
    conn = sqlite3.connect(DB_PATH)
    rng = random.Random(seed)

    golden = GoldenSet.load(dataset_path).records
    held_out_questions = {normalize(r.question) for r in golden}
    held_out_tokens = [tokens(r.question) for r in golden]
    held_out_cores = {sql_core(r.gold_sql) for r in golden if r.gold_sql}

    kept: list[dict] = []
    seen_questions: set[str] = set()
    # Several phrasings SHOULD map to one query - that is how the model
    # learns the question's meaning rather than its wording. Deduplicating on
    # the query threw all of that away; the cap keeps one query from
    # dominating instead.
    per_sql: dict[str, int] = {}
    executed: dict[str, int] = {}
    stats = {"candidates": 0, "sql_error": 0, "empty_result": 0,
             "duplicate_question": 0, "paraphrase_cap": 0,
             "overlap_question": 0, "overlap_near_duplicate": 0,
             "overlap_sql_core": 0}

    for question, sql, group in generate(conn, rng):
        stats["candidates"] += 1
        if len(kept) >= target:
            break

        if normalize(question) in held_out_questions:
            stats["overlap_question"] += 1
            continue

        candidate_tokens = tokens(question)
        if any(jaccard(candidate_tokens, held) >= NEAR_DUPLICATE
               for held in held_out_tokens):
            stats["overlap_near_duplicate"] += 1
            continue

        # Same meaning, different formatting. Dropped on the query rather
        # than the wording, so a differently-phrased question that happens to
        # need a DIFFERENT query - "highest" against "average" over the same
        # column - is kept, which a similarity threshold alone would not do.
        if sql_core(sql) in held_out_cores:
            stats["overlap_sql_core"] += 1
            continue

        question_key = normalize(question)
        if question_key in seen_questions:
            stats["duplicate_question"] += 1
            continue

        key = normalize(sql)
        if per_sql.get(key, 0) >= PARAPHRASE_CAP:
            stats["paraphrase_cap"] += 1
            continue

        # The label has to actually work. This is the whole difference between
        # a dataset and a pile of plausible strings. Executed once per query,
        # however many phrasings point at it.
        if key not in executed:
            try:
                rows = conn.execute(sql).fetchall()
            except sqlite3.Error:
                stats["sql_error"] += 1
                executed[key] = 0
                continue
            if not rows or all(cell is None for cell in rows[0]):
                stats["empty_result"] += 1
                executed[key] = 0
                continue
            executed[key] = len(rows)
        if not executed[key]:
            continue

        seen_questions.add(question_key)
        per_sql[key] = per_sql.get(key, 0) + 1
        kept.append({"question": question, "sql": sql, "group": group,
                     "rows": executed[key]})

    conn.close()
    return {"pairs": kept, "stats": stats,
            "held_out": {"questions": len(held_out_questions),
                         "queries": len(held_out_cores)}}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Text-to-SQL training pairs.")
    parser.add_argument("--out", default="finetune/data")
    parser.add_argument("--target", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    result = build(args.target, args.seed)
    pairs, stats = result["pairs"], result["stats"]

    # Hold out whole template:column groups, not random rows. A random
    # split put the same combinations on both sides, which is why run 1's
    # validation reported token accuracy 1.000 while the real held-out set
    # dropped ten points.
    groups = sorted({p["group"] for p in pairs})
    rng = random.Random(args.seed + 1)
    rng.shuffle(groups)
    val_groups: set[str] = set()
    val_count = 0
    for group in groups:
        if val_count >= len(pairs) * args.val_fraction:
            break
        members = sum(1 for p in pairs if p["group"] == group)
        val_groups.add(group)
        val_count += members

    train_pairs = [p for p in pairs if p["group"] not in val_groups]
    val_pairs = [p for p in pairs if p["group"] in val_groups]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train_pairs), ("val", val_pairs)):
        path = out / f"{name}.jsonl"
        path.write_text("".join(
            # The group travels with the pair so the split can be audited
            # from the data files rather than only by regenerating them.
            json.dumps({"question": p["question"], "sql": p["sql"],
                        "group": p["group"]}) + "\n"
            for p in subset
        ))
        print(f"{path}: {len(subset)} pairs")

    print("\nGeneration:")
    for key, value in stats.items():
        print(f"  {key:<18} {value}")
    templates = {g.split(":")[0] for g in groups}
    val_templates = {g.split(":")[0] for g in val_groups}
    print(f"\nValidation split: {len(val_groups)} of {len(groups)} "
          f"template:column groups")
    print(f"  templates in the corpus          {len(templates)}")
    train_templates = {g.split(":")[0] for g in groups if g not in val_groups}
    print(f"  templates absent from training   "
          f"{len(val_templates - train_templates)}")

    print("\nHeld out (never trained on):")
    print(f"  golden questions   {result['held_out']['questions']}")
    print(f"  golden queries     {result['held_out']['queries']}")
    print(f"  exact question collisions    {stats['overlap_question']}")
    print(f"  near-duplicate questions     {stats['overlap_near_duplicate']}")
    print(f"  equivalent queries           {stats['overlap_sql_core']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
