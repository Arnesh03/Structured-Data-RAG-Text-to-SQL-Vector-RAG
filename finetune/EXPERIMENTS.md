# Fine-tuning log

One section per run. Config, command, result, and what it taught. Numbers
here come from `finetune/score_generations.py`, which imports the harness's
own comparator rather than reimplementing it — verified by re-scoring the
hosted model's stored run and reproducing its 15/28 exactly.

Raw training logs live in `finetune/logs/` and are not tracked: megabytes of
progress-bar carriage returns. This file is the record.

## Hardware

4× NVIDIA H200 (143,771 MiB each), 192 cores, 1 TB RAM, Ubuntu 22.04,
driver 580.159.03, CUDA 12.4. Shared box — two other users hold memory on
all four cards, so every run here pins one GPU and stays off the rest.

`python3-venv` is not installed and there is no sudo, so the environment is
built with pip's `virtualenv` instead. torch 2.6.0+cu124, transformers
5.20.2, peft 0.21.3, trl 1.14.2.

---

## Run 1 — Qwen2.5-Coder-1.5B-Instruct + LoRA, 2026-11-30

```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train_lora.py \
    --data data --out runs/qwen1.5b-lora
```

LoRA r=16, alpha=32, dropout 0.05, on all attention and MLM projections.
3 epochs, lr 2e-4 cosine, 20 warmup steps, batch 8 × accum 2, bf16,
`completion_only_loss=True`, max_length 1280. 3,048 train / 339 val pairs.

**9m 33s** on one H200, 11 GiB peak, 16.0 samples/s. Adapter 71 MB.

Final: train_loss 0.0081, eval_loss 3.46e-05, mean_token_accuracy 1.000.

### Results on the 28 held-out golden-set SQL questions

| | strict (4 dp) | 2 dp | invalid SQL | p50 | p95 | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| hosted Llama (`baseline-5d8d95aa`) | 0.536 | **0.857** | 0.000 | — | — | — |
| Qwen2.5-Coder-1.5B base | **0.750** | 0.786 | 0.107 | 0.42s | 0.96s | 80.4 |
| Qwen2.5-Coder-1.5B + LoRA | 0.643 | 0.750 | **0.000** | **0.29s** | **0.42s** | 90.3 |

`strict` is the comparator as shipped. `2 dp` is the same comparison at the
precision the prompt tells the model to round to. Neither is "the" score;
the gap between them is how much of the metric is formatting.

### What it taught

**The fine-tune lost accuracy and won everywhere else.** Invalid SQL went
0.107 → 0.000, p95 latency more than halved (0.96s → 0.42s) because the
model stopped padding queries — 726 output tokens against 1,041 for the
same 28 questions. Execution accuracy fell on both rules.

**The accuracy loss is my dataset's fault, not the method's.** Of 10 strict
failures, 6 are the prompt-versus-gold convention conflict that also sinks
the hosted model (rounding ×3, row order ×2, unit scaling ×1). The other 4
are real, and each traces to a gap in what I generated:

- `q_sql_003`, `q_sql_021`, `q_sql_024` — "which condition has the longest
  average stay" returns **every** condition ordered descending, with no
  `LIMIT 1`. Every ranking template I wrote asks for an explicit count
  ("which 3", "which 5"); not one asks for the single top row. The model
  learned "ranking question → GROUP BY + ORDER BY" and never saw a reason
  to cap it.
- `q_sql_020` — "patients older than 60" became
  `WHERE age_group = '60+'`, a category that does not exist (the real
  values are `60-74` and `75+`). I generated no numeric range filters at
  all, so every filter it trained on was `column = 'literal'`.

So the model faithfully learned a distribution narrower than the one it is
evaluated on. That is the ordinary way fine-tuning fails, and it is visible
only because the evaluation set was built separately and held out properly.

**My validation split is uninformative.** `eval_loss` 3.46e-05 with token
accuracy 1.000 is not a model that generalises; it is a random 10% of the
same templates, so it measures template memorisation. A split that held out
whole templates, or whole columns, would have predicted the golden-set drop.
The random split did not, and could not.

**The latency comparison is not yet apples to apples.** The hosted run's
stored `elapsed` is p50 12.49s, but that is the full pipeline — route call,
SQL call, answer call, plus network. The 0.29s here is SQL generation only.
Isolating the hosted SQL call is needed before any speedup is claimed.

### Next, in order of value

1. Add single-row ranking templates (`LIMIT 1`) and numeric range filters
   (`age > 60`, `length_of_stay_days > 10`) to `make_dataset.py`. These are
   4 of the 10 failures and cost nothing to generate. — **done, run 2**
2. Split validation by template rather than at random, so the eval number
   means something before the golden set is touched. — **done, run 2**
3. Settle the prompt-versus-gold conflict. 6 of 10 remaining failures are
   not a model problem and no amount of training will move them. — open

---

## Run 2 — same model, the two gaps closed, 2026-11-30

```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train_lora.py \
    --data data --out runs/qwen1.5b-lora-v2
```

Identical hyperparameters to run 1 — same model, r=16, 3 epochs, lr 2e-4,
batch 8 × accum 2. **Only the dataset changed**, so any difference in the
result is attributable to the data rather than to tuning.

### What changed in the data

| | run 1 | run 2 |
| --- | --- | --- |
| train / val pairs | 3,048 / 339 | 3,490 / 469 |
| pairs with `LIMIT 1` | 0 | **384** |
| pairs with a `>` comparison | 0 | **188** |
| template families | 10 | 15 |
| validation split | random 10% of rows | 20 of 123 `template:column` groups |
| golden-equivalent queries rejected | 52 | 74 |

Three new families close the gaps run 1 exposed:

- `single_top` and `most_common` produce the one-row ranking shape
  (`ORDER BY ... DESC LIMIT 1`). Run 1 got three of these wrong because
  every ranking template it saw asked for an explicit count.
- `numeric_filter`, `numeric_count` and `numeric_group` produce comparison
  filters over `age`, `length_of_stay_days` and `billing_amount`. Run 1
  invented `age_group = '60+'` because every filter it had seen was an
  equality against a literal.

The validation split now holds out whole `template:column` groups, verified
from the data files: 103 training groups, 20 validation groups, **0
overlap**, and **no template appears only in validation** — every shape is
learned, only particular combinations are unseen. That asks whether the
model can apply a known shape to a column it has not seen in that shape.
Run 1's random split put the same combinations on both sides, scored 1.000
token accuracy, and failed to predict a ten-point drop.

The rejected-query count rising from 52 to 74 is expected and reassuring:
the new templates deliberately generate golden-shaped SQL — `q_sql_003`'s
own query is among what they produce — and the filter catches it on query
meaning after stripping `ROUND`, `ORDER BY`, `LIMIT` and aliases. The shape
is taught through other columns; the 28 evaluation items stay untouched.
Verified independently: 0 query-meaning overlap, highest question
similarity 0.89.

### Results

**11m 00s** on one H200, 657 steps, train_loss 0.0068.

| | strict (4 dp) | 2 dp | invalid SQL | p50 | p95 | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| hosted Llama (`baseline-5d8d95aa`) | 0.536 | 0.857 | 0.000 | — | — | — |
| Qwen2.5-Coder-1.5B base | 0.750 | 0.786 | 0.107 | 0.42s | 0.96s | 80.4 |
| run 1 | 0.643 | 0.750 | 0.000 | 0.29s | 0.42s | 90.3 |
| **run 2** | 0.714 | **0.893** | **0.000** | **0.28s** | 0.65s | 83.4 |

### What it taught

**Both fixes worked, and the evidence is in the failure buckets, not the
headline number.** Run 1 had four genuine errors. Run 2 has none:

| cause | run 1 | run 2 |
| --- | --- | --- |
| genuine semantic difference | 4 | **0** |
| rounding only | 3 | 5 |
| row order only | 2 | 2 |
| unit scaling | 1 | 1 |
| invalid SQL | 0 | 0 |

`q_sql_020` now writes `WHERE age > 60` instead of inventing
`age_group = '60+'`. `q_sql_024`, `q_sql_003` and `q_sql_021` now cap their
ranking queries at one row. Those are precisely the four cases the two new
template families were built for, and 384 `LIMIT 1` pairs plus 188
comparison filters moved all four.

**Every remaining failure is the harness's own prompt-versus-gold conflict.**
Five rounding, two row order, one unit scaling. The model is doing what the
prompt tells it; the gold queries do something else. On the comparator that
does not count formatting as error, a 1.5B model fine-tuned for eleven
minutes scores **0.893 against the hosted model's 0.857** — with no invalid
SQL and sub-second generation.

**The split fix did NOT work, and that matters more than the win.**
`eval_loss` 3.77e-05, token accuracy **1.000** — the same uninformative
result as the random split. Holding out whole `template:column` groups was
not enough, and the reason is structural: in templated data the question
determines the query compositionally, so a shape plus a column name is
enough to reconstruct the SQL exactly. **No split of a templated corpus can
validate a model trained on it.** The only validation here that carries
information is the 28 golden questions, which a person wrote independently.

That is worth stating plainly because it cuts against the obvious instinct:
generating more synthetic data would raise nothing but confidence. The
measurement has to come from outside the generator.

**Still not an apples-to-apples latency claim.** The hosted p50 of 12.49s is
the full pipeline — route call, SQL call, answer call, network. 0.28s here is
SQL generation on a local H200. Isolating the hosted SQL call is still
required before any speedup figure is quoted.

### Next, in order of value

1. Settle the prompt-versus-gold conflict. All 8 remaining failures are
   there, and no amount of training will move them. — **done, below**
2. Isolate the hosted SQL-generation call so the latency comparison means
   something. — open
3. Serve the adapter (vLLM on this box) and measure throughput under
   concurrency, which is where a local small model actually pays off. — open

---

## The conflict, settled — 2026-11-30

Not a training run. Three owners, three fixes, and one change rejected.

| problem | owner | fix |
| --- | --- | --- |
| 5 rounding failures | comparator | `FLOAT_PRECISION` 4 → 2, the precision the prompt mandates |
| 1 unit scaling | golden set | `q_sql_005` asked for a "share" with no units; now asks for a percentage |
| 2 row order | prompt | order a time series by its period, not by the aggregate |

**Rejected:** `q_sql_007` asks about "patients", which the prompt defines as
`COUNT(DISTINCT patient_id)`, while its gold used `COUNT(*)`. Matching the
prompt looked obviously right until the data was checked: four hospitals tie
on 7 distinct patients and `LIMIT 5` takes three of them in whatever order
SQLite returns. A label that depends on a tie-break is not a label. The
question now asks about admissions, where the top five are 10, 10, 9, 9, 8 —
exactly five, deterministic. A test asserts no gold query cuts a top-N
inside a tie.

### Every run, re-scored

No pipeline was re-run. Scoring is a separate stage, so the stored traces
were simply re-scored — zero LLM calls.

| | 2 dp (shipped) | 4 dp (legacy) | invalid SQL |
| --- | --- | --- | --- |
| hosted Llama | 0.536 → **0.893** | 0.571 | 0.000 |
| Qwen2.5-Coder-1.5B base | 0.750 → 0.821 | 0.786 | 0.107 |
| run 1 | 0.643 → 0.786 | 0.679 | 0.000 |
| **run 2** | 0.714 → **0.929** | 0.750 | 0.000 |

**The hosted model gained 36 points from a measurement fix.** Run 2 is the
best model on the fixed rule at 0.929, and its only two remaining failures
are the row-order cases — which the prompt fix addresses but which need a
regeneration to show, since the stored SQL was produced under the old prompt.

**The model ordering is now sane.** Under the old rule the untuned 1.5B
(0.750) outranked the hosted model (0.536). It no longer does: 0.821 against
0.893.

### The noise floor was partly the instrument

Re-scoring both identical-pipeline runs at 2 dp:

| | 4 dp | 2 dp |
| --- | --- | --- |
| `baseline-415fc924` | 0.481 | 0.852 |
| `baseline-5d8d95aa` | 0.536 | 0.893 |
| drift | **0.054** | **0.041** |

A quarter of what had been recorded as model run-to-run variance was the
comparator counting `ROUND(x, 2)` as an error. So the gate got *stricter*:
`NOISE_FLOOR` 0.054 → 0.041 and `DEFAULT_THRESHOLD` 0.08 → 0.06. Worth
remembering about any noise floor — some of it may be the instrument.

`reports/baseline.json` was regenerated from the re-scored run. Exactly one
metric moved (`sql_execution_accuracy` 0.536 → 0.893); every other value is
byte-identical, including the judged ones, which is the evidence that the
change was surgical rather than sweeping.

---

## What fine-tuning cost: instruction-following — 2026-11-30

The prompt fix above should have cleared the last two failures. Regenerating
with the run 2 adapter under the new prompt changed **nothing**: still 0.929,
still the same two row-order failures.

The same prompt on the untuned base model, side by side:

```
base_v3   q_sql_006: ORDER BY cast(admission_month as text)   <- followed the new rule
tuned_v3  q_sql_006: ORDER BY sum_billing_amount desc         <- ignored it
base_v3   q_sql_022: ORDER BY year desc                       <- by the period
tuned_v3  q_sql_022: ORDER BY n desc                          <- by the aggregate
```

**The untuned model reads the new instruction and obeys it. The fine-tuned
one cannot, because it was taught the opposite 3,490 times.** That is the
operational cost of fine-tuning, measured rather than asserted: behaviour
that used to be a prompt edit is now a retrain. Worth knowing before putting
a tuned model behind a prompt somebody will want to change.

It also means the training labels are part of the system's contract. A prompt
rule the generator contradicts is a rule the model will not follow.

### Generator fixes for run 3

- `_series_order()`: grouping by `admission_year` or `admission_month` orders
  by that period; everything else by the aggregate. 134 pairs now order by a
  period, while 103 still order by the aggregate — correctly, because those
  are top-N questions where the ranking *is* the answer.
- `admission_month` was not a dimension at all, so no template produced the
  monthly series `q_sql_006` asks for. Added, with a `monthly_series` family.
- 4,480 pairs, up from 3,959. Leakage re-verified: 0 query-meaning overlap,
  highest question similarity 0.89.

### Run 3 results — and why 28/28 is the end of this eval set

**12m 52s**, train_loss 0.0061, 4,019 train / 461 val.

| | 2 dp (shipped) | 4 dp (legacy) | invalid SQL | p50 | p95 |
| --- | --- | --- | --- | --- | --- |
| hosted Llama | 0.893 | 0.571 | 0.000 | — | — |
| Qwen2.5-Coder-1.5B base | 0.821 | 0.786 | 0.107 | 0.42s | 0.96s |
| run 1 | 0.786 | 0.679 | 0.000 | 0.29s | 0.42s |
| run 2 | 0.929 | 0.750 | 0.000 | 0.28s | 0.65s |
| **run 3** | **1.000** | 0.821 | **0.000** | 0.31s | 0.44s |

Both ordering cases flipped, as predicted:

```sql
q_sql_006  ... GROUP BY admission_month ORDER BY admission_month
q_sql_022  ... GROUP BY admission_year  ORDER BY admission_year
```

**28/28 is not 1.00.** The Clopper-Pearson 95% lower bound on 28 successes
out of 28 is **0.899**, so the defensible claim is "above 0.90", not
"perfect". Quoting 1.000 off 28 items would be the same kind of mistake as
the 0.536 this project started by finding.

**And the golden set is now exhausted as a discriminator.** It cannot rank
anything above run 3, so every further change to the SQL arm is unmeasurable
on it. That is the real result of this sequence: three runs took the eval set
from useful to saturated.

**What this number does and does not say.** The 28 items were held out
properly — zero exact matches, zero query-meaning overlap, highest question
similarity 0.89, checked independently of the generator each time. But the
training distribution was *deliberately* shaped to cover the same question
types, twice, in response to failures on this very set. That is legitimate
engineering and it is also how a benchmark stops measuring generalisation:
the items are unseen, the distribution is not. The honest reading is
"in-distribution competence on hospital-admissions SQL", not "this model
writes good SQL".

### Next, in order of value

1. A harder eval set, written without reference to the generator — different
   question types (joins once the schema has more tables, nested
   aggregates, questions with no answer), and ideally written by someone
   other than whoever wrote the templates. — **done, below**
2. Isolate the hosted SQL-generation call so the latency comparison means
   something. Still open, still the weakest claim here.
3. Serve the adapter under concurrency, which is where a local small model
   actually pays off and where a single-request p50 says nothing.

---

## The hard set — and the conclusion it reverses, 2026-11-30

`evalkit/golden/hard_set.jsonl`, 25 items in 13 categories the generator
cannot produce: comparisons against the overall average, aggregates of
aggregates, `HAVING` then rank, repeat-visit reasoning over `patient_id`,
within-group percentages (where the prompt's own percentage formula is wrong,
because it divides by the table total), conditional pivots, window functions
and running totals, a median via `OFFSET`, date arithmetic, `IN`/`!=`
filters, and three unanswerable questions that look answerable.

Verified outside the generator's reach: **0** queries it also produces, and
highest question similarity **0.62** against 0.89 for the easy set. A test
enforces both, so the set cannot quietly drift into the training
distribution.

| | easy set (28) | hard set (22) | invalid SQL (hard) |
| --- | --- | --- | --- |
| hosted Llama | 0.893 | **0.857** | 0.000 |
| Qwen 1.5B base | 0.821 | 0.273 | 0.273 |
| run 2 | 0.929 | 0.364 | 0.045 |
| run 3 | **1.000** | **0.364** | 0.091 |

**This reverses the headline.** On the easy set a tuned 1.5B matched and then
beat a hosted 70B. On questions neither model's training anticipated, the
hosted model scores 0.857 and the tuned one 0.364. The parity was
in-distribution and nothing more.

What survives is the reliability gain, and it does transfer: invalid SQL on
the hard set is 0.273 for the base model against 0.045 for run 2. Fine-tuning
on this data taught the model to write *well-formed* SQL for this schema. It
did not teach it to reason about queries it had not been shown.

So the defensible claim is narrow and worth stating exactly: a 1.5B model
fine-tuned for eleven minutes handles the routine 80% of this workload at
sub-second latency with almost no malformed output, and should hand anything
structurally unfamiliar to a larger model. That is a router, not a
replacement.

### The refusal items found something worse

`hallucinated` is **1.000** on the hard set: the hosted pipeline answered all
three unanswerable questions.

```
Q: Which doctor has the best patient recovery rate?
A: Doctor Melissa Brown has the best patient recovery rate, achieving a
   **100.00 %** recovery rate across **7** admissions.
```

There is no recovery column, no outcome column, nothing from which a
recovery rate could be computed. The model invented the metric, computed a
number, and reported it with a name attached. `h_sql_025` likewise produced a
table of "patient-paid amounts" from a schema that holds only a single
billing total.

The SQL arm has no refusal path — it attempts every question that routes to
it — and that was a known gap. It is now a measured one, on items built to
provoke it. Of everything in this log, this is the finding that would matter
in production: a confident fabrication about a named doctor's clinical
outcomes is worse than any wrong number.

### Two harness fixes that came out of building the set

**`SQL_TIMEOUT`.** `h_sql_019` as a correlated subquery re-scans 55,000 rows
per row and takes over two minutes. The gold is now a join, but a *model* can
write that shape, so `run_query` has a ceiling enforced through SQLite's
progress handler — SQLite has no statement timeout. Verified to abort at
15.0s and leave normal queries at 6ms. The same failure as an LLM call with
no timeout, which once hung scoring for 20 hours.

**The median item is deterministic by luck.** The value at the median offset
is unique, but 5,157 billing amounts are duplicated somewhere in the table.
Recorded in the item's notes, because the next person to change the data
needs to know.

---

## Refusals: the fabrication is gone, and it cost ~10 points — 2026-11-30

Two mechanisms, because the three fabrications had three shapes:

```
NULL AS average_satisfaction_score                  a column from a literal
SUM(CASE WHEN test_results='Normal'...)
  AS recovery_rate                                  a real column proxying
billing_amount AS patient_paid                      a concept the data lacks
```

The last two are valid SQL over real columns whose *alias* asserts a meaning
the data cannot support, so nothing syntactic catches them. So: a
`CANNOT_ANSWER` sentinel the model emits instead of a query, with the prompt
naming the specific traps; plus `reject_fabricated_columns()`, a
deterministic guard against `NULL AS <alias>`, because a prompt rule is a
request rather than a guarantee.

| hard set | before | after |
| --- | --- | --- |
| `hallucinated` | **1.000** | **0.000** |
| `abstained` | 0.000 | 1.000 |
| `route_correct` | 0.955 | 1.000 |
| answerable questions wrongly refused | — | **0** |
| `sql_execution_accuracy` | 0.857 | 0.727 / 0.773 |

```
Q: Which doctor has the best patient recovery rate?
before: Doctor Melissa Brown ... **100.00 %** recovery rate across **7** admissions.
after:  I cannot answer that from the admissions data: recovery outcome column.
```

### The accuracy cost is real, and here is how that was established

The 0.857 → 0.727 reading could have been noise, and asserting either way
without a noise floor is the exact failure this project exists to catch. The
hard set had none — 0.041 was measured on 28 *easier* questions. So the hard
set was run twice with nothing changed:

| | `sql_execution_accuracy` |
| --- | --- |
| `baseline-d0987774` | 0.727 |
| `baseline-c85b4d3f` | 0.773 |
| **drift, nothing changed** | **0.045** |

Exactly one question flips between identical runs: `h_sql_016`, the `RANK()`
window one. So the hard set's noise floor is about 4.5 points, close to the
easy set's 4.1.

Averaging the two post-change runs gives 0.750 against 0.857 before — a
**10.7-point drop against a 4.5-point floor**, so roughly 2.4× noise. It is
probably real. The honest caveat: the "before" figure is a single run, so its
own variance is unknown; a clean attribution would need two pre-change runs
as well.

The mechanism is visible in the diffs. Three questions started adding or
dropping output columns — `h_sql_004` gained a `COUNT(*)`, `h_sql_016` lost
its `RANK()` — which is what tends to happen when ~80 words of new
instruction compete for attention with the formatting rules. Nothing was
wrongly refused; `sql_invalid` stayed at 0.000, which is where a wrong
refusal would show.

**The trade, stated rather than buried:** about 10 points of execution
accuracy on hard queries, in exchange for a system that no longer invents a
named doctor's clinical outcomes. For a healthcare pipeline that is an easy
trade.

---

## The terse rule: cheaper, and it misses the one that matters — 2026-11-30

The verbose rule is ~80 words and names three specific traps. Cutting it to 9
— just the sentinel and "never substitute a related column" — tests whether
the accuracy cost was the instruction or its length.

| rule | valid runs | mean | refused `h_sql_024`? |
| --- | --- | --- | --- |
| pre-refusal | 0.857 | 0.857 | no — fabricated a 100% recovery rate |
| verbose, ~80 words | 0.727, 0.773 | 0.750 | **yes, both runs** |
| terse, 9 words | 0.818 | 0.818 (n=1) | **no** |

The terse rule recovers most of the accuracy and then answers the single most
dangerous question in the set, proxying "recovery rate" with average length
of stay — the same fabrication shape, on the item that names a real doctor.
Naming the traps was doing the work, not the word count.

**So the verbose rule stays.** Ten points of execution accuracy on hard
queries is the price of a refusal that fires reliably, and that is the right
way round for a clinical pipeline.

### The near miss, which is the more useful finding

The terse rule's second run read **0.889** — better than everything else —
and it was garbage. Seven of its 25 questions hit provider rate limits. The
metrics were computed over the 18 that survived, and the four hard questions
that dropped out were not a random sample. The 429 responses were even stored
as `sql_query = None`, which reads identically to a deliberate refusal.

A run can therefore fail a third of its questions and still emit a full set
of plausible, better-looking numbers. That is the same failure as every other
one in this log: a measurement that is confidently wrong rather than
obviously broken.

Two fixes:

- `errored` is now a metric on every run, so the error rate sits in the
  aggregate instead of needing someone to go looking. `evalkit.score` prints
  a loud warning naming the count and saying the run is not comparable.
- the gate's comparability check refuses a run with any errored questions,
  alongside the corpus and dataset-size axes. Re-scored, that run now
  reports `errored 0.280` and the gate blocks it by name.

I nearly reported the 0.889 as a result. The only reason I did not is that
the refusal traces were inspected one by one, and three identical
`RateLimitError` strings do not look like three independent refusals.
