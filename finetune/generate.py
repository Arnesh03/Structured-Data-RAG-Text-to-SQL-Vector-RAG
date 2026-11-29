"""
Generate SQL for the held-out questions, with and without the adapter.

Runs on the GPU box, which has no database - so this only produces queries
and timings. Executing and scoring them happens back in the harness, where
the comparator and the golden set already live. Splitting it that way means
the fine-tune is graded by exactly the same code as the hosted model was,
rather than by a second scorer written to flatter it.

Decoding is greedy, because the pipeline runs at temperature 0. A sampled
comparison against a deterministic baseline measures the sampler.

Usage (on the GPU box):
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python generate.py \
      --questions data/eval_questions.jsonl --out runs/base.jsonl
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python generate.py \
      --questions data/eval_questions.jsonl --adapter runs/qwen1.5b-lora \
      --out runs/tuned.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def clean(text: str) -> str:
    """
    Strip what a model adds around SQL despite being told not to.

    The prompt says "no markdown fences, no explanation". Models comply
    unevenly, and the pipeline's own parser is lenient, so being lenient
    here too keeps the comparison about the SQL rather than about who
    obeyed the formatting instruction.
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text[3:]
        if text.lower().startswith("sql"):
            text = text[3:]
    text = text.strip()
    # Keep only up to the first statement terminator.
    if ";" in text:
        text = text.split(";")[0]
    return " ".join(text.split())


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SQL for held-out questions.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA directory, or omit for base")
    parser.add_argument("--questions", default="data/eval_questions.jsonl")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = Path(args.data)
    prefix = (data / "prompt_prefix.txt").read_text()
    suffix = (data / "prompt_suffix.txt").read_text()
    questions = [json.loads(line) for line in
                 Path(args.questions).read_text().splitlines() if line.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()   # fold LoRA in, so timings are fair
    model.eval()

    label = args.adapter or f"{args.model} (base)"
    print(f"generating with {label} for {len(questions)} questions")

    results = []
    for item in questions:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prefix + item["question"] + suffix}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")

        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
        results.append({
            "question_id": item["question_id"],
            "question": item["question"],
            "sql": clean(raw),
            "raw": raw.strip(),
            "elapsed_s": round(elapsed, 4),
            "output_tokens": int(len(new_tokens)),
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
        })
        print(f"  {item['question_id']:<12} {elapsed:5.2f}s  {results[-1]['sql'][:70]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in results))

    total = sum(r["elapsed_s"] for r in results)
    tokens = sum(r["output_tokens"] for r in results)
    times = sorted(r["elapsed_s"] for r in results)
    print(f"\n{out}: {len(results)} queries")
    print(f"  p50 {times[len(times) // 2]:.2f}s   "
          f"p95 {times[int(len(times) * 0.95)]:.2f}s   "
          f"mean {total / len(results):.2f}s")
    print(f"  {tokens} output tokens, {tokens / total:.1f} tokens/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
