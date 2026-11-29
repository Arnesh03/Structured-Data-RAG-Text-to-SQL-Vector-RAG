"""
The CI gate: fails a pull request that makes the system measurably worse.

Two numbers in here are empirical rather than chosen, and both come from
running the same unchanged pipeline twice (runs baseline-415fc924 and
baseline-5d8d95aa):

  SQL execution accuracy moved 0.852 -> 0.893 across those runs with nothing
  in that path changed - same database, same questions, temperature 0. That
  4.1-point swing is the model's own run-to-run variance.

So a threshold below ~4 points does not detect regressions, it detects noise.
NOISE_FLOOR records the measurement and DEFAULT_THRESHOLD sits above it.

It used to say 5.4 points, measured on the same two runs when the comparator
compared floats at 4 decimal places. A quarter of what was called model
variance was the comparator counting ROUND(x, 2) as an error, and it
disappeared when the precision was fixed rather than when the model changed.
Re-scoring the stored traces was enough to find that - no second pipeline
run, because scoring is a separate stage from running.

The gate also runs the FULL golden set rather than a sample. Comparing a
20-question stratified sample against a baseline computed over 66 questions
is not comparing like with like: precision@k over 11 RAG questions differs
from precision@k over 26 by sampling alone, before any code changes.

That was a workflow fix, and a workflow file is the wrong place to enforce
it: anyone can pass --sample and get a green tick over the wrong population.
So the gate now checks comparability itself, on two axes - the questions
asked and the documents indexed - and refuses rather than compares when
either differs. The corpus axis is the one that actually bit: CI builds from
a gitignored data directory and the real PDFs are downloaded, not committed,
so without `make corpus` a runner indexes 37 generated chunks instead of
3,212 real ones. precision@4 is 0.71 on the small corpus and 0.37 on the
real one - and because that difference points UPWARD, a gate that only looks
for regressions would have waved it through.
"""
from __future__ import annotations

import argparse
import json
import sys

from evalkit.report import BASELINE_JSON, LOWER_IS_BETTER
from evalkit.store import DEFAULT_DB, TraceStore

# Measured, not guessed. See the module docstring.
NOISE_FLOOR = 0.041

# Comfortably above the noise floor, so a failure means something.
DEFAULT_THRESHOLD = 0.06

# Metrics where a regression is a safety problem rather than a quality
# tradeoff, held to a tighter bar. Not zero: `hallucinated` is measured over 12
# questions, so a single flip moves it 0.083, and a gate that fails on one
# flipped question fails constantly and gets ignored.
SAFETY_METRICS = ("hallucinated", "sql_invalid")
SAFETY_THRESHOLD = 0.05


def comparable(baseline: dict, run: dict) -> tuple[list[str], list[str]]:
    """
    Whether these two runs measure the same thing. Returns (blockers, notes).

    A blocker means the metrics are not comparable and no threshold can
    rescue them, so the gate stops instead of reporting a delta that reads
    as a code change but is a change of population.

    An unrecorded value is unknown, not equal: it earns a note, because runs
    predate this bookkeeping and refusing them would break the gate for a
    reason that is not a real mismatch.
    """
    blockers, notes = [], []

    # A run with errored questions is not comparable to one without: the
    # metrics are computed over whatever survived, and what dropped out was
    # not a random sample. One rate-limited run read 0.889 against a clean
    # 0.750 purely because four hard questions never ran.
    if run.get("errored_rate"):
        blockers.append(
            f"  errored questions: {run['errored_rate']:.1%} of this run failed "
            f"- metrics are over the remainder, so the denominator differs"
        )

    for field, label, remedy in (
        ("corpus", "indexed corpus", "run `make corpus` to fetch the real documents"),
        ("dataset_size", "golden set size", "gate the full set, not a sample"),
    ):
        want, got = baseline.get(field), run.get(field)
        if want is None or got is None:
            notes.append(f"  {label}: not recorded on both sides, not checked")
        elif want != got:
            blockers.append(f"  {label}: baseline {want}, this run {got} - {remedy}")

    return blockers, notes


def compare(
    baseline: dict[str, float],
    current: dict[str, float],
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[list[str], list[str]]:
    """
    Pure comparison: returns (failures, notes).

    Kept free of file and database access so it can be tested directly. The
    caller supplies the numbers; this decides what they mean.
    """
    failures, notes = [], []

    for metric, base_value in sorted(baseline.items()):
        if metric not in current:
            notes.append(f"  {metric}: not measured in this run")
            continue

        delta = current[metric] - base_value
        worse = delta > 0 if metric in LOWER_IS_BETTER else delta < 0
        if not worse:
            continue

        limit = SAFETY_THRESHOLD if metric in SAFETY_METRICS else threshold
        if abs(delta) > limit:
            failures.append(
                f"  {metric}: {base_value:.3f} -> {current[metric]:.3f} "
                f"({delta:+.3f}, limit {limit:.3f})"
            )

    return failures, notes


def check(run_id: str, db_path=DEFAULT_DB, threshold: float = DEFAULT_THRESHOLD) -> int:
    if not BASELINE_JSON.exists():
        print(f"No {BASELINE_JSON}; nothing to gate against.")
        print("Create it once with: make eval-save-baseline")
        return 0

    payload = json.loads(BASELINE_JSON.read_text())
    store = TraceStore(db_path)
    current = store.aggregate(run_id)

    if not current:
        print(f"No scores recorded for {run_id}; nothing to compare.", file=sys.stderr)
        return 1

    print(f"Gate for {run_id} against baseline {payload['run_id']}")

    info = dict(store.run_info(run_id) or {})
    info["errored_rate"] = current.get("errored", 0.0)
    blockers, shape_notes = comparable(payload, info)
    for note in shape_notes:
        print(note)
    if blockers:
        print(f"\nFAILED: this run is not comparable to the baseline")
        for blocker in blockers:
            print(blocker)
        print("\nThe metrics were not compared: a delta across different "
              "populations measures the population, not the change.")
        return 1

    failures, notes = compare(payload["metrics"], current, threshold)

    print(f"  threshold {threshold:.3f}, safety {SAFETY_THRESHOLD:.3f}, "
          f"measured noise floor {NOISE_FLOOR:.3f}")
    for note in notes:
        print(note)

    if failures:
        print(f"\nFAILED: {len(failures)} metric(s) regressed")
        for failure in failures:
            print(failure)
        return 1

    print("\nPASSED: no metric regressed beyond its limit")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate a run against the committed baseline.")
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    run_id = args.run_id or TraceStore(args.db).latest_run("baseline")
    if not run_id:
        print("No run to gate.", file=sys.stderr)
        return 1
    return check(run_id, args.db, args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())
