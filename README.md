# 🏥 Healthcare Structured Data RAG

**A hybrid RAG system with an intelligent query router**, built on 55,500 hospital
admission records. One chat interface answers both *"which condition has the longest
average stay?"* and *"who qualifies for financial assistance?"* — because a router
decides which of two very different pipelines should handle each question.

```
                        ┌─────────────────────────────────────┐
                        │        LLM Query Router             │
   User question  ───►  │  quantitative? ──► sql              │
                        │  qualitative?  ──► rag              │
                        └──────────┬──────────────┬───────────┘
                                   │              │
                    ┌──────────────▼───┐     ┌────▼─────────────────┐
                    │  Text-to-SQL     │     │  Vector RAG          │
                    │  SQLite          │     │  FAISS + MiniLM      │
                    │  54,966 rows     │     │  5 policy PDFs       │
                    └──────────────┬───┘     └────┬─────────────────┘
                                   │              │
                                   └──────┬───────┘
                                          ▼
                          grounded answer + the SQL that ran
                          or the passages that were retrieved
```

The router never sees the data. It sees the question, picks a lane, and the chosen
pipeline does the rest — so a question about *billing amounts* becomes a `GROUP BY`,
and a question about *the billing policy* becomes a vector search.

---

## What's in the box

| Layer | What it does |
|---|---|
| **Preprocessing** (`preprocess.py`) | Cleans the raw Kaggle CSV: normalizes scrambled-case names, tidies hospital names, drops duplicate and impossible rows, repairs negative charges, derives length of stay / age group / billing per day. Writes an auditable JSON report of every change. |
| **Database** (`database.py`) | Loads the clean frame into a single wide, commented `admissions` table with eight indexes. |
| **Documents** (`vectorstore.py`) | Renders five hospital policy documents to PDF, chunks them, embeds them locally with `all-MiniLM-L6-v2`, and indexes them in FAISS. |
| **Router** (`router.py`) | LLM classifier with a keyword-heuristic fallback, so routing degrades instead of failing. |
| **Text-to-SQL** (`sql_chain.py`) | Generates SQL, validates it is a single read-only statement, executes it on a read-only connection, and turns the rows back into prose. |
| **Vector RAG** (`rag_chain.py`) | Retrieves the top-k passages and answers strictly from them, refusing when the context doesn't cover the question. |
| **API** (`server.py`) | FastAPI. Answers stream back as server-sent events, one per pipeline stage. |
| **Frontend** (`web/`) | Next.js 16 · React 19 · Tailwind v4 · Recharts. Streaming chat, an analytics dashboard, the cleaning audit trail, and the document corpus. |

---

## Documentation

| | |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | How a question becomes an answer: the router, both pipelines, the safety model, streaming |
| [Data](docs/DATA.md) | The dataset, every cleaning step, the schema, the document corpus |
| [API](docs/API.md) | Endpoint reference, payload shapes, the SSE event protocol |
| [Development](docs/DEVELOPMENT.md) | Setup, commands, configuration, testing, troubleshooting |
| [Deployment](docs/DEPLOYMENT.md) | Shipping it as one container: the Dockerfile, sizing, hosting options |

---

## The dataset

`healthcare_dataset.csv` — 55,500 synthetic hospital admissions, 15 columns.
It is deliberately messy, which is the point of the preprocessing step:

| Problem in the raw file | What preprocessing does |
|---|---|
| `Bobby JacksOn`, `LesLie TErRy` — scrambled case | Title-cases 55,467 names, preserving `O'Brien`, `Smith-Jones`, `McDonald`, `de la Cruz` |
| `Hernandez Rogers and Vang,` — trailing commas, dangling conjunctions | Tidies 13,519 hospital names |
| 534 byte-identical rows | Dropped as duplicate admissions |
| 106 negative billing amounts | Treated as sign errors; magnitude kept, rounded to cents |
| `18856.281305978155` | Rounded to 2 decimals |
| No patient key, no stay length, no age band | Derives `patient_id`, `length_of_stay_days`, `age_group`, `admission_month`, `billing_per_day` and three more |

**55,500 rows in → 54,966 rows out (99.0% retained), 15 columns → 23.**
The full audit trail lives in `data/preprocessing_report.json` and is rendered in
the app's **Data** tab. Every step is documented in [docs/DATA.md](docs/DATA.md).

### The document corpus

The RAG side answers from five documents covering what the table can't:

- **Patient Admission & Triage Policy** — admission types, ED triage levels, pre-admission testing, room assignment, observation status
- **Insurance, Billing & Financial Assistance Policy** — the five providers, pre-authorization, billing timelines, charity care, surprise-billing protections
- **Clinical Care Guidelines** — inpatient protocols for all six conditions in the data, the five formulary medications, and what a test result means
- **Discharge, Follow-Up & Readmission Policy** — discharge criteria, medication reconciliation, follow-up windows, readmission review
- **Patient Rights & FAQ** — visiting hours, medical records, HIPAA, advance directives, interpretation

---

## Quick start

```bash
make install                                  # venv + Python deps + npm install
echo 'GROQ_API_KEY=gsk_your_key_here' > .env  # free key: console.groq.com/keys
make setup                                    # clean data, build SQLite + FAISS
```

The default chat model is `openai/gpt-oss-120b` on Groq. Groq retires models
fairly often, so if a request comes back `model_not_found`, check what your key
can reach at [console.groq.com/docs/models](https://console.groq.com/docs/models)
and set `GROQ_MODEL` in `.env`.

Then run the two servers in separate terminals:

```bash
make api    # FastAPI on http://127.0.0.1:8010
```

```bash
make web    # Next.js on http://localhost:3000
```

`make setup` takes a couple of minutes the first time — it downloads a ~90 MB
embedding model. Everything after that is local and instant.

### Without Node

```bash
make gradio   # the same pipeline in a Gradio chat UI, port 7860
make cli      # interactive terminal chat
make demo     # scripted questions across both routes
make stats    # dataset aggregates, no LLM needed
```

### Switching providers

Three providers are supported; change one line in `.env`:

| `LLM_PROVIDER` | Key | Notes |
|---|---|---|
| `groq` (default) | `GROQ_API_KEY` | Free tier, fastest. Retires models often — see below. |
| `deepseek` | `DEEPSEEK_API_KEY` | Paid, no free tier; an empty balance returns `402 Insufficient Balance`. |
| `openai` | `OPENAI_API_KEY` | Standard OpenAI models. |

DeepSeek and OpenAI both speak the OpenAI API and share a client in
[`llm.py`](llm.py), differing only in base URL. Nothing outside that module
knows which provider is in use.

---

## Try it

**Text-to-SQL route**
- How many admissions are there for each medical condition?
- What is the average billing amount by insurance provider?
- Which medical condition has the longest average length of stay?
- How many emergency admissions were there in 2023?
- What share of admissions had abnormal test results?
- Which 5 hospitals treated the most cancer patients?

**Vector RAG route**
- What do the emergency department triage levels mean?
- Does an elective admission need pre-authorization?
- What is the inpatient blood glucose target for diabetic patients?
- Who qualifies for financial assistance or charity care?
- What happens if a neutropenic cancer patient develops a fever?
- How do I request a copy of my medical records?

---

## The interface

Four tabs, one backend:

- **Ask** — streaming chat. Each answer shows the route it took, the pipeline
  stages as they run, and its evidence: the generated SQL with a live result
  table (switchable to a chart), or the retrieved passages with their source
  documents.
- **Dashboard** — KPIs and nine charts computed in SQL: admissions over time,
  condition mix, admission types, insurer billing, age bands, test results,
  length of stay.
- **Data** — the cleaning pipeline as an audit trail, step by step with counts,
  next to the table schema the SQL prompt actually sees.
- **Documents** — the policy corpus behind the RAG route.

Light and dark themes, keyboard-driven composer, and every panel keeps its state
across tab switches.

---

## Safety and guardrails

The SQL path is the sharp edge, so it is fenced in three places:

1. **Prompt** — the model is told to emit one read-only `SELECT`.
2. **Validation** — `validate_sql()` rejects multiple statements, anything that
   isn't `SELECT`/`WITH`, and any DDL/DML keyword. `enforce_limit()` caps rows.
3. **Connection** — queries execute over `file:...?mode=ro`, so even a query that
   slipped past validation cannot write.

The RAG path answers only from retrieved context and returns a fixed refusal when
the documents don't cover the question. Both answer prompts state that these are
historical records and institutional policies, not medical advice.

Routing itself never hard-fails: if the LLM is unreachable or returns something
unparseable, a keyword heuristic decides.

The full reasoning is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Testing

```bash
make test
```

109 tests, all offline — a scripted `FakeListChatModel` stands in for the LLM, so
no API key is needed. Coverage spans name normalization and the row-drop rules,
the SQLite schema and its category vocabularies, SQL cleaning and the read-only
guard, retrieval relevance per document, the dashboard aggregations, the streaming
event order for both routes, and every API endpoint including the SSE stream.

---

## Project layout

```
config.py             every tunable, env-overridable
llm.py                provider factory (Groq | OpenAI), cached
preprocess.py         raw CSV -> clean frame + audit report
database.py           clean frame -> SQLite
policies_content.py   the policy corpus, as text
vectorstore.py        corpus -> PDFs -> chunks -> FAISS
router.py             question -> "sql" | "rag"
sql_chain.py          Text-to-SQL, validated and executed read-only
rag_chain.py          retrieve -> answer strictly from context
analytics.py          dashboard aggregations, pure SQL
pipeline.py           initialize / answer / answer_events
server.py             FastAPI + SSE
app.py                Gradio fallback UI
cli.py                terminal interface
tests/                109 offline tests
web/                  Next.js 16 frontend
```

---

## Stack

Python · LangChain · SQLite · FAISS · sentence-transformers · Groq (or OpenAI) ·
FastAPI · pandas · Next.js 16 · React 19 · TypeScript · Tailwind CSS v4 · Recharts

---

> The dataset is synthetic and used for demonstration only. Nothing here is
> medical advice, and no real patient data is involved.

---

## Evaluation harness

Every quality claim in this README traces back to a reproducible run. The
harness lives in `evalkit/` and imports the pipeline as a library without
modifying it.

### The finding

Growing the corpus from 37 self-authored chunks to 3,212 chunks of CMS manuals
and HIPAA regulations **halved retrieval precision@4, 0.712 to 0.365, while
recall@4 held at 1.000.**

That pair of numbers says something a single number would have hidden. The real
documents are acting as *distractors*, not as answer sources: the gold policy
PDFs are short and semantically close to the questions, so they still rank in
the top 4, while real chunks crowd in around them. Precision falls because the
competition got real; recall holds because the target is still easy to pick out.
Retrieval will not be genuinely hard until the golden set contains questions
whose answers live in the CMS and HIPAA text.

**Most of the SQL "failures" were the comparator, not the SQL — and fixing it
moved the metric 36 points.** This section is kept as the record of a bug the
harness found in itself. 0.536 looked like a capability ceiling.
`make eval-diagnose` re-executes every gold query and sorts the failures by
cause, and the breakdown was not what the single number suggested:

| cause | n |
| --- | --- |
| rounding only — agrees at 2 dp | 9 |
| row order only | 1 |
| unit scaling — fraction vs percent | 1 |
| extra columns in the prediction | 1 |
| **genuine semantic difference** | **1** |

Nine of thirteen failures are a model that writes `ROUND(avg, 2)` against a
comparator that compares at four decimals. One is a different `ORDER BY` key
over the same rows. One is `0.3354` against `33.54`, from a question that asks
for a "share" and never says in what units. One returns the gold columns plus
extras. Exactly one is a real disagreement — `COUNT(*)` against
`COUNT(DISTINCT patient_id)` for "which hospitals treated the most cancer
patients" — and there the model is arguably right.

So 27 of 28 queries are defensible, and the metric says 15. That gap is
measurement, and it is worth stating plainly because the obvious response to
0.536 — fine-tune the model — would have trained it to reproduce the gold
queries' formatting habits instead of fixing anything.

The second number in that output is deliberately *not* presented as the
system's score. It is what the comparator would report if it stopped counting
formatting as error, and the distance between the two is the thing to act on.

**What was changed, and who owned each problem.** The comparator owned number
formatting, so `FLOAT_PRECISION` went from 4 to 2 — the precision the prompt
instructs the model to round to. The golden set owned the underspecified
questions: `q_sql_005` asked for a "share" without units and now asks for a
percentage, matching the form the prompt mandates. The prompt owned the
ordering advice, and now says to order a time series by its period rather
than by the aggregate.

One change was considered and rejected. `q_sql_007` asks about "patients",
which the prompt defines as `COUNT(DISTINCT patient_id)`, while its gold used
`COUNT(*)`. Switching the gold would have matched the prompt — and four
hospitals tie on 7 distinct patients, so `LIMIT 5` would take three of them
in whatever order SQLite happened to return. A label whose value depends on a
tie-break is not a label, so the question was reworded to ask about
admissions, which is exact. There is a test asserting no gold query cuts a
top-N inside a tie.

| re-scored under the fixed rules | 2 dp (shipped) | 4 dp (legacy) | invalid SQL |
| --- | --- | --- | --- |
| hosted Llama | **0.893** | 0.571 | 0.000 |
| Qwen2.5-Coder-1.5B base | 0.821 | 0.786 | 0.107 |
| Qwen2.5-Coder-1.5B + LoRA (run 2) | **0.929** | 0.750 | 0.000 |

The ordering is now sane. Under the old rule the untuned 1.5B model scored
above the hosted one; it no longer does. All of this came from re-scoring
stored traces — no pipeline re-run, because running and scoring are separate
stages.

**The noise floor is about 4 points.** SQL execution accuracy moved 0.852 to
0.893 across these two runs, and nothing in that path changed — same database,
same 28 questions, same prompts, temperature 0. That swing is run-to-run
variance in the model, and it is the single most useful number here: any
ablation difference smaller than ~4 points on this dataset is not a result.

It read 5.4 points until the comparator was fixed. A quarter of what was
being called model variance was the comparator counting `ROUND(x, 2)` as an
error, which is worth knowing about any noise floor: part of it may be the
instrument.

| metric | 37 chunks | 3,212 chunks |
| --- | --- | --- |
| routing accuracy | 0.981 | 1.000 |
| keyword heuristic alone | 0.963 | 0.963 |
| SQL execution accuracy | 0.852 | 0.893 |
| invalid SQL | 0.000 | 0.000 |
| precision@4 | 0.712 | **0.365** |
| recall@4 | 1.000 | 1.000 |
| MRR | 1.000 | 0.917 |
| nDCG@4 | 0.981 | 0.919 |
| faithfulness | 0.962 | 0.944 |
| hallucination rate | 0.667 | 0.667 |

Two further results worth stating plainly:

**The keyword router nearly matches the LLM router** — 0.963 against 1.000. An
LLM call sits in the hot path of every query to buy under four points of routing
accuracy, which is a cost worth questioning rather than assuming.

**Two thirds of unanswerable questions get answered anyway.** Part of that is
structural rather than hallucination: a question routed to the SQL arm has no
refusal path at all, since that arm generates a query and reports whatever comes
back. Separating "invented a fact" from "had no way to decline" is the next
thing to fix.

All figures come from `make eval` at commit `146809e`, scored with the judge
described below. The judge itself is **not yet validated** — run
`make eval-kappa` before treating faithfulness or correctness as measurements
rather than estimates.

### Reproduce it

```bash
make install        # once
make setup          # build the SQLite DB and the FAISS index
make eval           # baseline over the golden set, then score it
make eval-report    # markdown report in reports/
```

### Why four metric families

The pipeline is hybrid, so it has four surfaces where a plain RAG project has
one. Each needs its own kind of measurement:

| Surface | Metrics | LLM in the loop? |
| --- | --- | --- |
| Router | accuracy, keyword-fallback rate, standalone heuristic accuracy, confusion matrix | no |
| Text-to-SQL | execution accuracy, invalid-SQL rate, exact match | no |
| Vector retrieval | precision@k, recall@k, MRR, nDCG@k | no |
| Generation | faithfulness, answer relevance, answer correctness, abstention | yes |

Three of the four are deterministic. Most of the numbers here carry no model
variance at all.

### How execution accuracy is defined

Generated SQL is graded on whether it *returns the same rows* as the gold
query, never on string similarity. The comparison rule:

- result sets compare as multisets, so duplicate rows count
- row order is ignored unless the gold query contains `ORDER BY`
- column order is ignored: each row's cells are sorted before comparison
- floats round to 4 decimal places, and `5` equals `5.0`
- `NULL` and `''` are distinct

### How abstention is defined

The golden set contains unanswerable questions that are deliberate near-misses
on real content. An answer counts as an abstention when it matches a refusal
pattern (including `rag_chain.NO_ANSWER`). `hallucinated` is the complement,
and it is the number worth leading with.

### The router's keyword fallback

`router.py` falls back to a keyword heuristic when the LLM errors or returns
something unparseable. The harness measures three things separately:
`fallback_used` (how often that path fires), `route_correct` (what the pipeline
achieved), and `keyword_correct` (what the heuristic alone would have achieved
on the same questions). If the heuristic is close, an LLM call can come out of
the hot path of every query.

### The golden set

`evalkit/golden/golden_set.jsonl`. Current composition: run `make eval-stats`.

Three families: quantitative (SQL arm), qualitative (vector arm), and
adversarial — unanswerable questions that measure hallucination, plus
ambiguous-route questions that need both arms at once and which a single-label
router cannot fully serve.

To grow it:

```bash
make eval-seed       # generate candidates
# review every candidate by hand, set "reviewed": true
make eval-promote    # merge the reviewed ones in
```

Candidates are never promoted unreviewed. Questions generated from the same
chunks the retriever indexes will flatter the retriever, so the review pass is
the part that makes the dataset worth anything. Record your keep rate here.

### Ablations

```bash
make eval-grid       # baseline plus every one-variable ablation
make eval-ablations  # the comparison table
```

Each config under `configs/ablations/` changes exactly one variable from the
baseline. That is a deliberate choice over grid search: a grid tells you which
settings won, a controlled ablation tells you why.

### Validating the judge

An LLM grading an LLM means nothing until it is checked against a human.

```bash
make eval-judge-export   # 50 answers to label, judge verdict hidden
# fill in human_faithful and human_correct
make eval-kappa          # Cohen's kappa
```

**Judge agreement:** _fill in after running it._ Report the kappa next to the
judged metrics whatever it turns out to be. Above ~0.8 the automated numbers
stand alone; 0.6–0.8 is usable with the caveat stated; below 0.6 means the
judge prompt needs work, which is itself a result.

### Two golden sets, and why the second one exists

`evalkit/golden/golden_set.jsonl` is the 66-question set the harness was
built around. After three fine-tuning runs a 1.5B model scores 28/28 on its
SQL arm, so it can no longer rank anything: it is saturated, and a saturated
benchmark reports confidence rather than quality.

`evalkit/golden/hard_set.jsonl` is 25 items in 13 categories the training
generator cannot produce — comparisons against the overall average,
aggregates of aggregates, `HAVING` then rank, repeat-visit reasoning,
within-group percentages, conditional pivots, window functions, a median via
`OFFSET`, date arithmetic, and three unanswerable questions that look
answerable. Run it with `make eval-hard`.

A test enforces the separation: zero queries shared with the training set,
and no question above 0.70 similarity to one (the easy set now sits at 0.89).
Without that, "harder set" degrades into the same set reworded.

| | easy set | hard set |
| --- | --- | --- |
| hosted Llama | 0.893 | **0.857** |
| Qwen2.5-Coder-1.5B base | 0.821 | 0.273 |
| Qwen2.5-Coder-1.5B + LoRA | **1.000** | **0.364** |

The second column is the honest one. A fine-tuned 1.5B matches a hosted 70B
on questions its training anticipated and collapses on questions it did not.
What transfers is the reliability: malformed SQL falls from 0.273 to 0.045.
The useful conclusion is a router — small model for the routine majority,
large model for anything structurally unfamiliar — not a replacement.

**The refusal items found a real problem, and it is fixed.** `hallucinated`
was 1.000 on the hard set: asked which doctor has the best patient recovery
rate, against a schema with no outcome column at all, the pipeline answered
*"Doctor Melissa Brown... **100.00 %** recovery rate across **7**
admissions"*. It invented the metric, computed a number, and attached a real
name from the data to a clinical claim.

The SQL arm can now decline. The model emits `CANNOT_ANSWER: <what is
missing>` instead of a query, and a deterministic guard rejects the other
shape this took — `NULL AS <alias>`, a column conjured from a literal and
given the name the question asked for. `hallucinated` is **0.000**,
`route_correct` went to 1.000, and **no answerable question is wrongly
refused**.

It cost about 10 points of execution accuracy on the hard set (0.857 against
0.750 averaged over two runs), which is above that set's measured 4.5-point
noise floor and so probably real: three questions started adding or dropping
output columns once ~80 words of new instruction competed with the
formatting rules. That trade — ten points on hard queries against a system
that does not fabricate clinical outcomes — is stated here rather than
buried, because it is the kind of thing a reader should get to disagree
with.

### The CI gate

`.github/workflows/eval.yml` runs the full golden set with the deterministic
evaluators on every pull request and compares it against
`reports/baseline.json`, which is committed and moves only by an explicit
`make eval-save-baseline`.

The thresholds are measured rather than chosen. Running the same unchanged
pipeline twice moved SQL execution accuracy 0.852 to 0.893, so the model's own
run-to-run variance is about 4 points; the gate fails at 6, and at 5 for
`hallucinated` and `sql_invalid`. A tighter bar would detect noise rather than
regressions, and a gate that cries wolf gets ignored.

Those read 5.4 and 8 until the comparator's float precision was fixed. The
gate got *stricter* as a result, because a quarter of the apparent variance
was the instrument rather than the model.

It runs the full set rather than a sample for the same reason: 20 questions
compared against a baseline over 66 differ by sampling alone.

**Before comparing anything, the gate checks that there is something to
compare.** A threshold only means something when both numbers were taken over
the same questions and the same documents, so `reports/baseline.json` records
the corpus fingerprint and the question count it was measured on, every run
records its own, and a mismatch stops the gate instead of producing a delta.

That check earns its place. The real documents are downloaded rather than
committed, so a runner that skips `make corpus` indexes the 37 generated
chunks instead of 3,212 real ones — and precision@4 is 0.71 on the small
corpus against 0.37 on the real one. The difference points *upward*, so a gate
watching for regressions would have called the wrong corpus an improvement.
Running `make eval` on the 37-chunk index and gating it against the real
baseline is the demonstration: the threshold check passes, and the
comparability check refuses.

**A gate that cannot run fails.** It needs `GROQ_API_KEY` as a repository
secret, because the pipeline needs an LLM to route, write SQL and answer,
and there is no key-free version to fall back to. That step used to print a
notice and exit 0, which produced a green tick for a check that had executed
nothing — twice, before anyone noticed. Forks are excluded by the job's
`if:`, so a missing key on the base repository is a misconfiguration and is
reported as one. The corpus fetch is `--strict` in CI for the same reason: a
dead government link fails at the fetch step, where the cause is, rather
than three steps later as a corpus mismatch.
