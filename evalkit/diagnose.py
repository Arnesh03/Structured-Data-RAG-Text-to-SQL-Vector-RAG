"""
Why did the SQL arm fail? Not how often - why.

`sql_execution_accuracy` is a single number, and a single number cannot tell
you whether a model writes bad SQL or whether the comparator is too strict.
Those two call for opposite responses: one is a modelling problem, the other
is a bug in the measurement, and acting on the wrong one wastes weeks.

So this reads the stored traces of a finished run, re-executes each gold
query, and puts every failure in exactly one bucket:

  ROUNDING   the two result sets agree once both are rounded to 2 dp. The
             model wrote ROUND(x, 2); the comparator compares at 4.
  ORDER      the gold query has ORDER BY, both return the same rows, and
             they are in a different sequence.
  SCALING    the same quantity in different units - 0.3354 against 33.54.
             Usually an ambiguous question ("what share", "what percentage")
             rather than a wrong query.
  COLUMNS    the prediction is a superset: every gold column is there, plus
             extras the question did not ask for.
  SEMANTIC   none of the above. A real disagreement about what the question
             means, which is the only bucket a better model could empty.

Buckets are tested in that order, and the order matters: a comparison that
sorts rows to ignore order will also report an order-only difference as a
rounding match, which is how the first version of this mislabelled a case.

Run it with:  python -m evalkit.diagnose [run_id]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

from evalkit.dataset import GOLDEN_SET, GoldenSet
from evalkit.store import DEFAULT_DB, TraceStore

ROUNDING = "rounding only (agrees at 2 dp)"
ORDER = "row order only"
SCALING = "unit scaling (fraction vs percent)"
COLUMNS = "extra columns in the prediction"
SEMANTIC = "genuine semantic difference"

# The precision the model tends to write, not the precision the comparator
# happens to use. A query that rounds money to paise is not a wrong query.
HUMAN_PRECISION = 2
SCALE_TOLERANCE = 0.01


def _key(rows, precision: int) -> list[tuple]:
    """Rows to a comparable form at one float precision, column order ignored."""
    out = []
    for row in rows or []:
        out.append(tuple(sorted(
            f"{round(float(cell), precision):.{precision}f}"
            if isinstance(cell, (int, float)) and not isinstance(cell, bool)
            else str(cell).strip()
            for cell in row
        )))
    return out


def _numbers(rows) -> list[float]:
    return [
        float(cell)
        for row in rows or []
        for cell in row
        if isinstance(cell, (int, float)) and not isinstance(cell, bool)
    ]


def classify(gold_rows, predicted_rows, gold_sql: str) -> str:
    """
    Which bucket this failure falls in. Pure: no database, no file access.

    Takes the two result sets that already disagree under the evaluator's own
    rule, so it never has to decide whether something passed.
    """
    gold_rows = gold_rows or []
    predicted_rows = predicted_rows or []
    ordered = "order by" in (gold_sql or "").lower()
    same_shape = bool(gold_rows) and len(gold_rows) == len(predicted_rows)

    # Order first. Anything below sorts rows, which would hide this.
    if ordered and same_shape:
        exact = _key(gold_rows, 4)
        if sorted(exact) == sorted(_key(predicted_rows, 4)) \
                and exact != _key(predicted_rows, 4):
            return ORDER

    if same_shape and sorted(_key(gold_rows, HUMAN_PRECISION)) \
            == sorted(_key(predicted_rows, HUMAN_PRECISION)):
        return ROUNDING

    gold_numbers, predicted_numbers = _numbers(gold_rows), _numbers(predicted_rows)
    if gold_numbers and len(gold_numbers) == len(predicted_numbers) and all(
        abs(g * 100 - p) < SCALE_TOLERANCE or abs(g - p * 100) < SCALE_TOLERANCE
        for g, p in zip(gold_numbers, predicted_numbers)
    ):
        return SCALING

    if same_shape and len(predicted_rows[0]) > len(gold_rows[0]):
        return COLUMNS

    return SEMANTIC


def diagnose(run_id: str, dataset_path=GOLDEN_SET, db_path=DEFAULT_DB) -> list[dict]:
    """Every failing SQL question in the run, with its bucket."""
    from sql_chain import run_query

    store = TraceStore(db_path)
    scores = store.scores_for(run_id, "sql_execution_accuracy")
    traces = {t["question_id"]: t for t in store.traces(run_id)}
    golden = {r.id: r for r in GoldenSet.load(dataset_path).records}

    findings = []
    for question_id, value in sorted(scores.items()):
        if value == 1.0:
            continue
        record, trace = golden[question_id], traces[question_id]
        try:
            _columns, gold_rows = run_query(record.gold_sql)
        except Exception as exc:  # noqa: BLE001 - a broken gold query is a dataset bug
            findings.append({"question_id": question_id, "cause": SEMANTIC,
                             "note": f"gold_sql failed to execute: {exc}"})
            continue
        findings.append({
            "question_id": question_id,
            "category": record.category,
            "question": record.question,
            "cause": classify(gold_rows, trace.get("rows"), record.gold_sql),
            "gold": " ".join((record.gold_sql or "").split()),
            "predicted": " ".join((trace.get("sql_query") or "").split()),
        })
    return findings


def report(run_id: str, dataset_path=GOLDEN_SET, db_path=DEFAULT_DB) -> str:
    findings = diagnose(run_id, dataset_path, db_path)
    scored = len(TraceStore(db_path).scores_for(run_id, "sql_execution_accuracy"))
    counts = Counter(f["cause"] for f in findings)

    lines = [f"SQL failures in {run_id}: {len(findings)} of {scored} scored", ""]
    for finding in findings:
        lines.append(f"  {finding['question_id']:<12} {finding['cause']}")
    lines += ["", "By cause:"]
    for cause, count in counts.most_common():
        lines.append(f"  {count:>3}  {cause}")

    real = counts.get(SEMANTIC, 0)
    passed = scored - len(findings)
    lines += [
        "",
        f"As measured:          {passed}/{scored} = {passed / scored:.3f}",
        f"Ignoring everything "
        f"but {SEMANTIC}: {scored - real}/{scored} = {(scored - real) / scored:.3f}",
        "",
        "The second number is not the system's score. It is the score the",
        "comparator would report if it were not counting formatting as error,",
        "and the gap between the two is how much of the metric is measurement.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Explain the SQL arm's failures.")
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--dataset", default=str(GOLDEN_SET))
    parser.add_argument("--db", default=str(DEFAULT_DB))
    args = parser.parse_args()

    run_id = args.run_id or TraceStore(args.db).latest_run("baseline")
    if not run_id:
        print("No run to diagnose. Run `make eval` first.", file=sys.stderr)
        return 1
    print(report(run_id, args.dataset, args.db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
