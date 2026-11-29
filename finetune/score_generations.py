"""
Score generated SQL against the golden set, under both comparison rules.

The fine-tune is graded by the harness's own comparator - imported, not
reimplemented - so the number is comparable to every run already in the
store. A second scorer written alongside a model it is meant to judge is
worth nothing.

Two rules are reported because the shipped one counts formatting as error:

  strict   exactly what evalkit/evaluators/sql.py does today: result sets
           compared at 4 decimal places.
  2dp      the same comparison at 2 decimals, which is the precision the
           prompt tells the model to round money to. Nine of the thirteen
           hosted-model failures in baseline-5d8d95aa are this difference
           and nothing else.

Neither is presented as "the" score. The pair is the finding: the distance
between them is how much of the metric is measurement rather than capability.

Usage:  python -m finetune.score_generations --generations runs/tuned.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evalkit.dataset import GOLDEN_SET, GoldenSet
from evalkit.diagnose import classify
from evalkit.evaluators.sql import normalize_cell, normalize_rows


def rows_at_precision(rows, ordered: bool, precision: int) -> list:
    """normalize_rows, but with the float precision as a parameter."""
    if rows is None:
        return []
    out = []
    for row in rows:
        cells = []
        for cell in row:
            if isinstance(cell, float):
                cells.append(f"{round(cell, precision):.{precision}f}")
            elif isinstance(cell, bool):
                cells.append(str(cell))
            elif isinstance(cell, int):
                cells.append(f"{float(cell):.{precision}f}")
            else:
                cells.append(normalize_cell(cell))
        out.append(tuple(sorted(cells)))
    return out if ordered else sorted(out)


def score(generations: Path, dataset_path=GOLDEN_SET) -> dict:
    from sql_chain import run_query

    golden = {r.id: r for r in GoldenSet.load(dataset_path).records}
    items = [json.loads(line) for line in
             generations.read_text().splitlines() if line.strip()]

    strict = tolerant = invalid = 0
    buckets: Counter = Counter()
    rows_out = []

    for item in items:
        record = golden[item["question_id"]]
        ordered = "order by" in record.gold_sql.lower()
        _columns, gold_rows = run_query(record.gold_sql)

        try:
            _columns, predicted_rows = run_query(item["sql"])
        except Exception as exc:  # noqa: BLE001 - an unrunnable query is the result
            invalid += 1
            buckets["invalid SQL"] += 1
            rows_out.append({**item, "strict": 0, "tolerant": 0,
                             "cause": "invalid SQL", "error": str(exc)[:120]})
            continue

        hit_strict = normalize_rows(predicted_rows, ordered) == \
            normalize_rows(gold_rows, ordered)
        hit_tolerant = rows_at_precision(predicted_rows, ordered, 2) == \
            rows_at_precision(gold_rows, ordered, 2)
        strict += int(hit_strict)
        tolerant += int(hit_tolerant)

        cause = None
        if not hit_strict:
            cause = classify(gold_rows, predicted_rows, record.gold_sql)
            buckets[cause] += 1
        rows_out.append({**item, "strict": int(hit_strict),
                         "tolerant": int(hit_tolerant), "cause": cause})

    total = len(items)
    times = sorted(i["elapsed_s"] for i in items if "elapsed_s" in i)
    seconds = sum(times) or 1.0
    tokens = sum(i.get("output_tokens", 0) for i in items)

    return {
        "total": total,
        "strict": strict,
        "tolerant": tolerant,
        "invalid": invalid,
        "buckets": dict(buckets),
        "latency": {
            "p50": times[len(times) // 2] if times else None,
            "p95": times[min(int(len(times) * 0.95), len(times) - 1)] if times else None,
            "mean": round(seconds / total, 3) if total else None,
            "tokens_per_s": round(tokens / seconds, 1) if times else None,
        },
        "detail": rows_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score generated SQL.")
    parser.add_argument("--generations", required=True)
    parser.add_argument("--dataset", default=str(GOLDEN_SET))
    parser.add_argument("--label", default=None)
    parser.add_argument("--failures", action="store_true", help="print each failure")
    args = parser.parse_args()

    path = Path(args.generations)
    result = score(path, args.dataset)
    total = result["total"]
    label = args.label or path.stem

    print(f"{label}: {total} held-out questions")
    print(f"  execution accuracy, strict (4 dp) : "
          f"{result['strict']}/{total} = {result['strict'] / total:.3f}")
    print(f"  execution accuracy, 2 dp          : "
          f"{result['tolerant']}/{total} = {result['tolerant'] / total:.3f}")
    print(f"  invalid SQL                       : "
          f"{result['invalid']}/{total} = {result['invalid'] / total:.3f}")
    if result["buckets"]:
        print("  strict failures by cause:")
        for cause, count in sorted(result["buckets"].items(), key=lambda kv: -kv[1]):
            print(f"    {count:>3}  {cause}")
    latency = result["latency"]
    if latency["p50"] is not None:
        print(f"  latency p50 {latency['p50']:.2f}s  p95 {latency['p95']:.2f}s  "
              f"mean {latency['mean']:.2f}s  {latency['tokens_per_s']} tok/s")

    if args.failures:
        print("\nfailures under the strict rule:")
        for item in result["detail"]:
            if item["strict"]:
                continue
            print(f"\n  {item['question_id']}  [{item['cause']}]")
            print(f"    Q    : {item['question']}")
            print(f"    PRED : {item['sql'][:150]}")
            if item.get("error"):
                print(f"    ERR  : {item['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
