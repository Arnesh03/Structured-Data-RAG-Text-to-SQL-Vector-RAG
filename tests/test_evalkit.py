"""
Offline tests for the eval harness.

Everything here runs without an API key, a database or a network call. The
harness grades the pipeline; these grade the harness, and a metric nobody
tested is a number nobody should trust.
"""
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

from evalkit.config import ConfigError, EvalConfig
from evalkit.dataset import GoldenRecord, GoldenSet
from evalkit.evaluators.generation import looks_like_refusal
from evalkit.evaluators.retrieval import RetrievalEvaluator
from evalkit.evaluators.router import RouterEvaluator, confusion_matrix
from evalkit.evaluators.sql import normalize_cell, normalize_rows
from evalkit.gate import (
    DEFAULT_THRESHOLD,
    NOISE_FLOOR,
    SAFETY_METRICS,
    SAFETY_THRESHOLD,
    comparable,
    compare,
)
from evalkit.diagnose import (
    COLUMNS,
    ORDER,
    ROUNDING,
    SCALING,
    SEMANTIC,
    classify,
)
from evalkit.judge_validate import cohens_kappa
from evalkit.store import TraceStore


# ── Config ────────────────────────────────────────────────────────────

def test_config_hash_ignores_key_order_and_value_type():
    a = EvalConfig.from_dict({"name": "a", "CHUNK_SIZE": 600, "RETRIEVER_TOP_K": 4})
    b = EvalConfig.from_dict({"name": "b", "RETRIEVER_TOP_K": "4", "CHUNK_SIZE": "600"})
    assert a.config_hash == b.config_hash


def test_config_hash_ignores_name_and_notes():
    a = EvalConfig.from_dict({"name": "x", "notes": "one", "CHUNK_SIZE": 600})
    b = EvalConfig.from_dict({"name": "y", "notes": "two", "CHUNK_SIZE": 600})
    assert a.config_hash == b.config_hash


def test_config_rejects_unknown_setting():
    # A typo must fail loudly, not silently evaluate the baseline twice.
    with pytest.raises(ConfigError, match="CHUNKSIZE"):
        EvalConfig.from_dict({"name": "typo", "CHUNKSIZE": 600})


def test_index_hash_changes_with_the_corpus(monkeypatch):
    """
    The same settings over a different corpus must not share an index.

    This is a regression test for a real bug: the key was built from chunk
    size, overlap and embedding model alone, so growing the corpus from 37 to
    3,212 chunks reused the old index and reported no change in retrieval.
    """
    import corpus

    config = EvalConfig.from_dict({"name": "baseline", "CHUNK_SIZE": 600})

    monkeypatch.setattr(corpus, "fingerprint", lambda: "corpus-a")
    before_index, before_config = config.index_hash, config.config_hash

    monkeypatch.setattr(corpus, "fingerprint", lambda: "corpus-b")
    assert config.index_hash != before_index, "a new corpus needs a new index"

    # The corpus is not a tunable setting, so results stay comparable across it.
    assert config.config_hash == before_config


def test_strict_corpus_fetch_fails_on_a_missing_document(monkeypatch, tmp_path):
    """
    Unattended, a skipped download must be an error at the fetch step.

    corpus.fetch() reports and skips a dead link, which is right at a
    terminal where someone reads the output. In CI it left the gate indexing
    the generated chunks, and the failure surfaced three steps later as an
    unexplained corpus mismatch.
    """
    import corpus

    monkeypatch.setattr(corpus, "POLICIES_DIR", tmp_path)
    monkeypatch.setattr(corpus, "fetch", lambda force=False: [])
    monkeypatch.setattr(sys, "argv", ["corpus.py", "--strict"])

    assert corpus.main() == 1


def test_a_complete_corpus_fetch_succeeds_under_strict(monkeypatch, tmp_path):
    import corpus

    for name in corpus.REAL_DOCUMENTS:
        (tmp_path / name).write_bytes(b"%PDF-1.4")

    monkeypatch.setattr(corpus, "POLICIES_DIR", tmp_path)
    monkeypatch.setattr(corpus, "fetch", lambda force=False: [])
    monkeypatch.setattr(sys, "argv", ["corpus.py", "--strict"])

    assert corpus.main() == 0


def test_a_missing_document_is_only_a_warning_without_strict(monkeypatch, tmp_path):
    # The interactive path stays forgiving: one dead link must not stop the
    # rest of the corpus from arriving.
    import corpus

    monkeypatch.setattr(corpus, "POLICIES_DIR", tmp_path)
    monkeypatch.setattr(corpus, "fetch", lambda force=False: [])
    monkeypatch.setattr(sys, "argv", ["corpus.py"])

    assert corpus.main() == 0


def test_index_hash_only_tracks_index_settings():
    base = {"name": "a", "CHUNK_SIZE": 600, "RETRIEVER_TOP_K": 4}
    changed_k = dict(base, RETRIEVER_TOP_K=8)
    changed_chunk = dict(base, CHUNK_SIZE=300)

    a = EvalConfig.from_dict(base)
    assert a.index_hash == EvalConfig.from_dict(changed_k).index_hash  # shares an index
    assert a.index_hash != EvalConfig.from_dict(changed_chunk).index_hash


# ── Dataset ───────────────────────────────────────────────────────────

def _sql_record(**overrides):
    data = {
        "id": "q1", "question": "how many?", "route_label": "sql",
        "category": "aggregate_simple", "gold_sql": "SELECT COUNT(*) FROM admissions",
    }
    data.update(overrides)
    return data


def test_answerable_sql_question_requires_gold_sql():
    with pytest.raises(ValueError, match="needs gold_sql"):
        GoldenRecord(**_sql_record(gold_sql=None))


def test_answerable_rag_question_requires_gold_doc_ids():
    with pytest.raises(ValueError, match="needs gold_doc_ids"):
        GoldenRecord(id="q1", question="what are visiting hours?",
                     route_label="rag", category="faq")


def test_rag_question_rejects_unknown_source_document():
    with pytest.raises(ValueError, match="unknown source document"):
        GoldenRecord(id="q1", question="?", route_label="rag", category="faq",
                     gold_doc_ids=["not_a_real_policy.pdf"])


def test_unanswerable_question_needs_no_ground_truth():
    record = GoldenRecord(id="q1", question="what is the mortality rate?",
                          route_label="sql", category="unanswerable", answerable=False)
    assert record.gold_sql is None


def test_duplicate_ids_are_rejected():
    records = [GoldenRecord(**_sql_record()), GoldenRecord(**_sql_record())]
    with pytest.raises(ValueError, match="duplicate question ids"):
        GoldenSet(records)


def test_stratified_sample_spreads_across_categories():
    records = [
        GoldenRecord(**_sql_record(id=f"q{i}", category=f"cat{i % 4}"))
        for i in range(40)
    ]
    sample = GoldenSet(records).stratified_sample(8)
    assert len(sample) == 8
    # Not the first 8 rows, which would all be cat0..cat3 in order.
    assert len({r.category for r in sample}) == 4


def test_the_committed_golden_set_loads_and_validates():
    dataset = GoldenSet.load()
    summary = dataset.summary()
    assert summary["total"] > 0
    assert summary["unanswerable"] > 0, "a set with no unanswerable questions cannot measure hallucination"


# ── SQL execution accuracy ────────────────────────────────────────────

def test_integers_and_floats_compare_equal():
    assert normalize_cell(5) == normalize_cell(5.0)


def test_floats_are_rounded_before_comparison():
    assert normalize_cell(1.000000001) == normalize_cell(1.0)


def test_none_is_distinct_from_empty_string():
    assert normalize_cell(None) != normalize_cell("")


def test_column_order_is_ignored():
    assert normalize_rows([["a", 1]], ordered=False) == normalize_rows([[1, "a"]], ordered=False)


def test_row_order_ignored_unless_gold_has_order_by():
    gold = [["a"], ["b"]]
    shuffled = [["b"], ["a"]]
    assert normalize_rows(gold, ordered=False) == normalize_rows(shuffled, ordered=False)
    assert normalize_rows(gold, ordered=True) != normalize_rows(shuffled, ordered=True)


def test_duplicate_rows_are_significant():
    assert normalize_rows([["a"], ["a"]], ordered=False) != normalize_rows([["a"]], ordered=False)


# ── Router ────────────────────────────────────────────────────────────

def _record(**kw):
    defaults = {"id": "q1", "route_label": "sql", "answerable": True, "question": "?"}
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def test_router_scores_correct_route_and_keyword_separately():
    metrics, _ = RouterEvaluator().score(
        {"route_predicted": "sql", "keyword_route": "rag", "fallback_used": False},
        _record(route_label="sql"),
    )
    assert metrics["route_correct"] == 1.0
    assert metrics["keyword_correct"] == 0.0
    assert metrics["fallback_used"] == 0.0


def test_router_skips_unanswerable_questions():
    metrics, detail = RouterEvaluator().score(
        {"route_predicted": "sql"}, _record(answerable=False)
    )
    assert metrics == {}
    assert detail["skipped"] == "unanswerable"


def test_confusion_matrix_counts_direction_of_error():
    dataset = [_record(id="a", route_label="sql"), _record(id="b", route_label="rag")]
    traces = [
        {"question_id": "a", "route_predicted": "rag"},   # sql misrouted to rag
        {"question_id": "b", "route_predicted": "rag"},
    ]
    matrix = confusion_matrix(traces, dataset)
    assert matrix["sql"]["rag"] == 1
    assert matrix["sql"]["sql"] == 0
    assert matrix["rag"]["rag"] == 1


# ── Retrieval ─────────────────────────────────────────────────────────

def _rag_record(gold):
    return SimpleNamespace(id="q1", question="?", route_label="rag",
                           answerable=True, gold_doc_ids=gold)


def test_perfect_retrieval_scores_one_everywhere():
    trace = {"route_predicted": "rag",
             "chunks": [{"file": "patient_faq.pdf"}, {"file": "patient_faq.pdf"}]}
    metrics, _ = RetrievalEvaluator().score(trace, _rag_record(["patient_faq.pdf"]))
    assert metrics["precision_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg_at_k"] == 1.0


def test_mrr_reflects_the_rank_of_the_first_hit():
    trace = {"route_predicted": "rag", "chunks": [
        {"file": "admission_policy.pdf"}, {"file": "patient_faq.pdf"}]}
    metrics, detail = RetrievalEvaluator().score(trace, _rag_record(["patient_faq.pdf"]))
    assert metrics["mrr"] == 0.5
    assert metrics["precision_at_k"] == 0.5
    assert detail["first_hit_rank"] == 2


def test_retrieval_not_scored_when_misrouted():
    trace = {"route_predicted": "sql", "chunks": []}
    metrics, detail = RetrievalEvaluator().score(trace, _rag_record(["patient_faq.pdf"]))
    assert metrics == {"retrieval_attempted": 0.0}
    assert detail["reason"] == "misrouted"


# ── Abstention ────────────────────────────────────────────────────────

def test_refusal_is_recognised():
    assert looks_like_refusal(
        "I don't have information about that in the hospital policy documents.")


def test_a_real_answer_is_not_a_refusal():
    assert not looks_like_refusal("Visiting hours are 10am to 8pm daily.")
    assert not looks_like_refusal(None)


# ── Judge validation ──────────────────────────────────────────────────

def test_kappa_is_one_for_perfect_agreement():
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)


def test_kappa_is_zero_when_agreement_is_only_chance():
    # Both label half and half, agreeing on exactly half: no skill.
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)


def test_kappa_punishes_a_constant_labeler():
    # The judge says "faithful" every time against a 50/50 truth. Percent
    # agreement would be 0.5; kappa correctly reports no skill.
    assert cohens_kappa([1, 1, 0, 0], [1, 1, 1, 1]) != pytest.approx(0.5)


# ── Store ─────────────────────────────────────────────────────────────

def test_traces_and_scores_round_trip(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    config = EvalConfig.from_dict({"name": "baseline", "CHUNK_SIZE": 600})
    run_id = store.start_run(config, "golden.jsonl", 1)

    store.record(run_id, "q1", {
        "route": "sql", "keyword_route": "sql", "answer": "42",
        "sql_query": "SELECT 42", "rows": [[42]], "ok": True, "elapsed": 1.0,
    })
    store.write_scores(run_id, "q1", {"route_correct": 1.0, "sql_execution_accuracy": 0.0})
    store.finish_run(run_id)

    trace = store.traces(run_id)[0]
    assert trace["route_predicted"] == "sql"
    assert trace["rows"] == [[42]]
    assert store.aggregate(run_id) == {"route_correct": 1.0, "sql_execution_accuracy": 0.0}
    assert store.latest_run("baseline") == run_id


def test_rescoring_replaces_rather_than_duplicates(tmp_path):
    # The whole design rests on being able to re-score a run in place.
    store = TraceStore(tmp_path / "t.db")
    config = EvalConfig.from_dict({"name": "baseline"})
    run_id = store.start_run(config, "golden.jsonl", 1)

    store.write_scores(run_id, "q1", {"faithfulness": 0.0})
    store.write_scores(run_id, "q1", {"faithfulness": 1.0})
    assert store.aggregate(run_id) == {"faithfulness": 1.0}


# ── The CI gate ───────────────────────────────────────────────────────

def test_gate_passes_when_nothing_regressed():
    failures, _ = compare({"route_correct": 0.9}, {"route_correct": 0.95})
    assert failures == []


def test_gate_fails_a_real_regression():
    failures, _ = compare({"route_correct": 0.95}, {"route_correct": 0.70})
    assert len(failures) == 1
    assert "route_correct" in failures[0]


def test_gate_ignores_movement_inside_the_noise_floor():
    """
    The number that matters: two runs of an UNCHANGED pipeline moved SQL
    execution accuracy 0.852 -> 0.893. A gate that fails on a swing that size
    is reporting model variance as a regression.

    These were 0.481 -> 0.536 when the comparator compared at 4 decimals. The
    drift shrank from 5.4 points to 4.1 when the precision was fixed, because
    part of the "variance" was formatting.
    """
    failures, _ = compare(
        {"sql_execution_accuracy": 0.893},
        {"sql_execution_accuracy": 0.852},  # the same drift, downwards
    )
    assert failures == [], "the measured noise floor must not trip the gate"


def test_the_default_threshold_sits_above_the_measured_noise_floor():
    assert DEFAULT_THRESHOLD > NOISE_FLOOR


def test_lower_is_better_metrics_are_read_the_right_way_round():
    # Hallucination falling is an improvement, however large the move.
    failures, _ = compare({"hallucinated": 0.60}, {"hallucinated": 0.10})
    assert failures == []

    # Rising past the safety threshold is a failure.
    failures, _ = compare({"hallucinated": 0.10}, {"hallucinated": 0.30})
    assert len(failures) == 1


def test_safety_metrics_are_held_to_a_tighter_bar():
    metric = SAFETY_METRICS[0]
    between = (SAFETY_THRESHOLD + DEFAULT_THRESHOLD) / 2

    failures, _ = compare({metric: 0.10}, {metric: 0.10 + between})
    assert len(failures) == 1, "a safety metric must fail below the ordinary threshold"

    failures, _ = compare({"faithfulness": 0.90}, {"faithfulness": 0.90 - between})
    assert failures == [], "an ordinary metric at the same delta must not"


# ── Refusing instead of fabricating ───────────────────────────────────

def test_the_sentinel_is_read_before_the_sql_cleaner_eats_it():
    """
    clean_sql() drops everything before the first SELECT, so a refusal has to
    be detected on the raw text. Check it in the order the pipeline does.
    """
    from sql_chain import refusal_reason

    assert refusal_reason("CANNOT_ANSWER: no satisfaction column exists") == \
        "no satisfaction column exists"
    assert refusal_reason("SELECT COUNT(*) FROM admissions") is None
    assert refusal_reason("") is None


def test_a_column_invented_from_a_literal_is_refused():
    """
    The real trace: SELECT hospital, NULL AS average_satisfaction_score.
    A column conjured from a NULL and given the name the question asked for.
    """
    from sql_chain import CannotAnswerError, prepare_sql

    with pytest.raises(CannotAnswerError, match="average_satisfaction_score"):
        prepare_sql("SELECT hospital, NULL AS average_satisfaction_score "
                    "FROM admissions GROUP BY hospital")


def test_an_ordinary_query_is_untouched_by_the_refusal_path():
    # A guard that refuses real questions is worse than no guard.
    from sql_chain import prepare_sql

    assert "SELECT COUNT(*)" in prepare_sql("SELECT COUNT(*) FROM admissions")


def test_the_refusal_wording_is_what_the_harness_detects():
    """
    The coupling that would break silently: sql_chain writes the refusal and
    evalkit decides whether it counts as an abstention. If the wording drifts
    out of _REFUSAL_PATTERNS, refusals start scoring as hallucinations and
    the metric moves for no reason anybody can see.
    """
    from evalkit.evaluators.generation import looks_like_refusal

    message = ("I cannot answer that from the admissions data: there is no "
               "outcome column.")
    assert looks_like_refusal(message)


# ── The comparison rule itself ────────────────────────────────────────

def test_floats_compare_at_the_precision_the_prompt_mandates():
    """
    The prompt tells the model to round monetary aggregates to 2 decimals.
    The comparator compared at 4, so 9 of 13 SQL failures in run
    baseline-5d8d95aa were the model obeying its instructions. Nothing in the
    suite pinned the precision, so moving it broke no test - which is how a
    load-bearing constant ends up wrong.
    """
    from evalkit.evaluators.sql import FLOAT_PRECISION, normalize_rows

    assert FLOAT_PRECISION == 2, "the prompt's precision, not an arbitrary one"

    gold = [("Asthma", 15.682142857)]
    rounded = [("Asthma", 15.68)]
    assert normalize_rows(rounded, False) == normalize_rows(gold, False)


def test_a_difference_larger_than_the_precision_is_still_caught():
    # Loosening the comparison must not stop it comparing.
    from evalkit.evaluators.sql import normalize_rows

    assert normalize_rows([("Asthma", 15.68)], False) != \
        normalize_rows([("Asthma", 15.71)], False)


def test_the_golden_set_agrees_with_the_prompt_on_percentages():
    """
    q_sql_005 asked for a "share" and its gold returned a fraction, while the
    prompt mandates ROUND(100.0 * ...). The question was underspecified, so
    the question was fixed; this pins that they now agree.
    """
    records = {r.id: r for r in GoldenSet.load().records}
    record = records["q_sql_005"]
    assert "percentage" in record.question.lower()
    assert "100.0 *" in record.gold_sql


def test_no_gold_query_cuts_a_top_n_inside_a_tie():
    """
    A label whose value depends on SQLite's tie-break order is not a label.
    q_sql_007 nearly became one: counting DISTINCT patients ties four
    hospitals on 7 and LIMIT 5 takes three of them arbitrarily.
    """
    import re

    from sql_chain import run_query

    from evalkit.dataset import GOLDEN_DIR

    records = [r for path in sorted(GOLDEN_DIR.glob("*.jsonl"))
               for r in GoldenSet.load(path).records]
    for record in records:
        if not (record.gold_sql and "limit" in record.gold_sql.lower()):
            continue
        match = re.search(r"limit\s+(\d+)", record.gold_sql, re.I)
        limit = int(match.group(1))
        if limit == 1:
            continue
        _columns, rows = run_query(record.gold_sql)
        if len(rows) < limit:
            continue
        # One more row than the limit, to see what sits just past the cut.
        wider = re.sub(r"limit\s+\d+", f"LIMIT {limit + 1}", record.gold_sql, flags=re.I)
        _columns, extra = run_query(wider)
        if len(extra) <= limit:
            continue
        last_in, first_out = rows[-1][-1], extra[limit][-1]
        assert last_in != first_out, (
            f"{record.id}: the row at the LIMIT boundary ties with the one "
            f"after it ({last_in}), so which rows come back is arbitrary"
        )


def test_the_hard_set_is_outside_the_generator_reach():
    """
    An eval set the training generator can also produce is not a harder set,
    it is the same set with new wording. The easy set now sits at 0.89
    question similarity to training data and is saturated; this one has to
    stay well clear.
    """
    import json

    from evalkit.dataset import GOLDEN_DIR
    from finetune.make_dataset import jaccard, sql_core, tokens

    hard_path = GOLDEN_DIR / "hard_set.jsonl"
    if not hard_path.exists():
        pytest.skip("no hard set")
    train_path = pathlib.Path("finetune/data/train.jsonl")
    if not train_path.exists():
        pytest.skip("training data not generated")

    hard = [r for r in GoldenSet.load(hard_path).records if r.gold_sql]
    train = [json.loads(line) for line in train_path.read_text().splitlines()]

    cores = {sql_core(p["sql"]) for p in train}
    assert not [r.id for r in hard if sql_core(r.gold_sql) in cores]

    worst = max(max(jaccard(tokens(r.question), tokens(p["question"])) for p in train)
                for r in hard)
    assert worst < 0.70, f"a hard item is {worst:.2f} similar to a training question"


def test_the_hard_set_tests_refusal():
    from evalkit.dataset import GOLDEN_DIR

    hard_path = GOLDEN_DIR / "hard_set.jsonl"
    if not hard_path.exists():
        pytest.skip("no hard set")
    records = GoldenSet.load(hard_path).records
    unanswerable = [r for r in records if not r.answerable]
    assert len(unanswerable) >= 3, "a hard set with no refusals tests only recall"
    assert all(r.gold_sql is None for r in unanswerable)


# ── Diagnosis: why the SQL arm failed ─────────────────────────────────

def test_a_rounded_answer_is_diagnosed_as_rounding():
    """
    The one that mattered: 9 of 13 failures in the baseline run were this.
    The model writes ROUND(avg, 2); the comparator compares at 4 decimals.
    """
    cause = classify(
        [("Asthma", 15.682142857)],
        [("Asthma", 15.68)],
        "SELECT medical_condition, AVG(x) FROM t GROUP BY medical_condition",
    )
    assert cause == ROUNDING


def test_order_is_checked_before_rounding():
    """
    Regression test for a bug in the first version of this file. Every check
    below ORDER sorts rows to ignore their sequence, so a difference that is
    ONLY sequence also satisfies the rounding check - and gets the wrong
    label, which would send someone looking for a rounding bug that is not
    there.
    """
    gold = [(2019, 7300), (2020, 11172)]
    predicted = [(2020, 11172), (2019, 7300)]
    assert classify(gold, predicted, "SELECT y, n FROM t ORDER BY y") == ORDER


def test_row_order_is_ignored_when_the_gold_query_does_not_order():
    # Without ORDER BY the gold query does not specify a sequence, so a
    # different one is not a difference at all; it reaches the next bucket.
    gold = [("a", 1.0), ("b", 2.0)]
    predicted = [("b", 2.0), ("a", 1.0)]
    assert classify(gold, predicted, "SELECT k, v FROM t") == ROUNDING


def test_a_percentage_against_a_fraction_is_diagnosed_as_scaling():
    assert classify([(0.3354,)], [(33.54,)], "SELECT share FROM t") == SCALING


def test_a_wider_prediction_is_diagnosed_as_extra_columns():
    gold = [("Male", 4574), ("Female", 4566)]
    predicted = [("Male", 4574, 4112, 50.04), ("Female", 4566, 4155, 49.96)]
    assert classify(gold, predicted, "SELECT gender, n FROM t") == COLUMNS


def test_a_real_disagreement_is_not_explained_away():
    # COUNT(*) against COUNT(DISTINCT patient_id): different numbers, same
    # shape, no formatting story. This bucket is the only one a better model
    # could empty, so nothing else may leak into it.
    gold = [("PLC Williams", 14), ("Smith Group", 11)]
    predicted = [("PLC Williams", 10), ("Smith Group", 8)]
    assert classify(gold, predicted, "SELECT hospital, n FROM t") == SEMANTIC


def test_an_empty_prediction_is_semantic_not_formatting():
    assert classify([("a", 1)], [], "SELECT k, v FROM t") == SEMANTIC


def test_a_run_with_errored_questions_is_refused():
    """
    The near miss: a rate-limited run scored 0.889 against a clean 0.750 and
    looked like an improvement. Seven of its 25 questions had 429'd, so the
    metrics were computed over 18 and the four hard questions that dropped
    out were not a random sample.
    """
    base = {"corpus": "abc", "dataset_size": 22}
    blockers, _ = comparable(base, dict(base, errored_rate=0.28))
    assert len(blockers) == 1
    assert "errored" in blockers[0]

    blockers, _ = comparable(base, dict(base, errored_rate=0.0))
    assert blockers == []


# ── Comparability: is this delta even meaningful? ─────────────────────

def test_a_run_over_the_same_population_is_comparable():
    base = {"corpus": "4cc5cdaa2eaf", "dataset_size": 66}
    blockers, _ = comparable(base, dict(base))
    assert blockers == []


def test_a_run_over_a_different_corpus_is_refused():
    """
    The bug this exists to catch: CI builds from a gitignored data directory,
    so without `make corpus` it indexes the 37 generated chunks and the
    baseline was measured over 3,212 real ones. precision@4 is 0.71 on the
    small corpus against 0.37 on the real one - a 35-point gap that points
    UPWARD, so a gate looking only for regressions calls it an improvement.
    """
    blockers, _ = comparable(
        {"corpus": "4cc5cdaa2eaf", "dataset_size": 66},
        {"corpus": "nocorpus", "dataset_size": 66},
    )
    assert len(blockers) == 1
    assert "corpus" in blockers[0]
    assert "make corpus" in blockers[0], "a blocker has to say how to fix it"


def test_a_sampled_run_is_refused():
    # The --sample 20 mistake, now enforced in code rather than in a YAML
    # file that any workflow edit can undo.
    blockers, _ = comparable(
        {"corpus": "abc", "dataset_size": 66},
        {"corpus": "abc", "dataset_size": 20},
    )
    assert len(blockers) == 1
    assert "golden set size" in blockers[0]


def test_an_unrecorded_population_is_a_note_not_a_blocker():
    # Runs predate this bookkeeping. Unknown is not a mismatch, and refusing
    # them would break the gate for a reason that is not a real one.
    blockers, notes = comparable(
        {"corpus": None, "dataset_size": 66}, {"corpus": "abc", "dataset_size": 66}
    )
    assert blockers == []
    assert any("corpus" in note for note in notes)


def test_both_axes_are_reported_together():
    # One run, two reasons. Fixing one and discovering the other on the next
    # CI pass wastes a full pipeline run.
    blockers, _ = comparable(
        {"corpus": "abc", "dataset_size": 66},
        {"corpus": "nocorpus", "dataset_size": 20},
    )
    assert len(blockers) == 2


def test_the_committed_baseline_records_its_population():
    # Without these the gate silently degrades to notes-only and compares
    # anything against anything.
    import json

    from evalkit.report import BASELINE_JSON

    payload = json.loads(BASELINE_JSON.read_text())
    assert payload.get("corpus"), "the committed baseline must name its corpus"
    assert payload.get("dataset_size"), "...and how many questions it asked"


def test_a_run_records_the_corpus_it_indexed(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    run_id = store.start_run(EvalConfig.from_dict({"name": "baseline"}), "g.jsonl", 3)
    assert store.run_info(run_id)["corpus"]


def test_a_metric_missing_from_the_run_is_a_note_not_a_failure():
    # CI scores without the judge, so faithfulness is absent. That is expected,
    # not a regression.
    failures, notes = compare(
        {"route_correct": 0.95, "faithfulness": 0.9}, {"route_correct": 0.95}
    )
    assert failures == []
    assert any("faithfulness" in note for note in notes)
