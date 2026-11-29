"""
LoRA fine-tune a small coder model on this database's Text-to-SQL pairs.

Runs on the GPU box and needs nothing from the project but the JSONL that
build_prompts.py produced: the prompts are already rendered from the real
pipeline prompt, so there is no second copy of it to drift.

Two choices worth stating:

  The chat template is applied here, not in the data file, because it belongs
  to the tokenizer. Swapping the base model changes the template, and a
  template baked into the data would silently stop matching.

  Loss is on the completion only. The prompt is ~820 tokens of schema and
  rules against ~40 tokens of SQL, so training on the whole sequence would
  spend 95% of the gradient teaching the model to recite its own prompt.

Usage (on the GPU box):
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python train_lora.py \
      --data data --out runs/qwen1.5b-lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_split(path: Path, tokenizer) -> list[dict]:
    """JSONL -> prompt/completion pairs with the model's own chat template."""
    examples = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        pair = json.loads(line)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": pair["user"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        examples.append({
            "prompt": prompt,
            "completion": pair["sql"].strip() + tokenizer.eos_token,
        })
    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA fine-tune for Text-to-SQL.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="runs/lora")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data = Path(args.data)
    train = Dataset.from_list(load_split(data / "train_prompted.jsonl", tokenizer))
    val = Dataset.from_list(load_split(data / "val_prompted.jsonl", tokenizer))
    print(f"train {len(train)}  val {len(val)}")

    lengths = [len(tokenizer(e["prompt"] + e["completion"])["input_ids"])
               for e in train.select(range(min(200, len(train))))]
    print(f"token length over a 200-example sample: "
          f"min {min(lengths)}  mean {sum(lengths) // len(lengths)}  max {max(lengths)}")
    if max(lengths) > args.max_length:
        print(f"WARNING: --max-length {args.max_length} truncates some examples, "
              f"which cuts the SQL off the end and teaches a broken label")

    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # Attention and MLP both. Attention-only is cheaper and leaves the
        # feed-forward layers unable to learn this schema's vocabulary.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        # TRL 1.14 dropped warmup_ratio for warmup_steps. 3048 examples at an
        # effective batch of 16 is ~190 steps an epoch, so 20 is roughly the
        # 3% the ratio used to mean.
        warmup_steps=20,
        logging_steps=10,
        # Stated rather than relied on: the prompt is 95% of every sequence,
        # and training on it would mostly teach schema recitation.
        completion_only_loss=True,
        packing=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        bf16=torch.cuda.is_bf16_supported(),
        max_length=args.max_length,
        report_to=[],
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=args.model,
        args=config,
        train_dataset=train,
        eval_dataset=val,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"\nadapter saved to {args.out}")

    metrics = trainer.evaluate()
    print("final eval:", {k: round(v, 4) for k, v in metrics.items()
                          if isinstance(v, (int, float))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
