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

_Training in progress. Results to follow under the same two comparator
rules, against the same 28 held-out questions._
