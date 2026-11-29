"""
Render training examples with the pipeline's own prompt.

The point of this file is that it imports SQL_PROMPT from sql_chain rather
than restating it. A fine-tune trained on a paraphrase of the real prompt is
measured under a prompt it never saw, and the gap shows up as a worse score
that looks like a training failure. So the prompt text, the schema dump and
the row cap all come from the running system, and if someone edits the
prompt later this file follows automatically.

The output is {"user", "sql"} pairs: the exact message text the pipeline
sends, and the SQL that should come back. The trainer wraps the message in
the model's own chat template and masks it, so the model is never rewarded
for reciting the schema.

Rendering happens here, on the machine with the database, so the GPU box
needs nothing but the resulting JSONL and the base model.

Usage:  python -m finetune.build_prompts --data finetune/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_prompt() -> tuple[str, str]:
    """
    The pipeline's user-message text with everything but the question filled in.

    Returns (prefix, suffix) around where the question goes, so each example
    is a string concatenation rather than a second template.
    """
    from config import SQL_MAX_ROWS
    from sql_chain import SQL_PROMPT, get_db

    schema = get_db().get_table_info()
    marker = "\x00QUESTION\x00"
    # format() stringifies the message list and prepends "Human: ", which the
    # model never sees: at inference LangChain sends this as a chat message
    # and the role lives in the envelope. Training on the stringified form
    # would teach the model to expect a prefix that is not there.
    messages = SQL_PROMPT.format_messages(
        top_k=SQL_MAX_ROWS, schema=schema, question=marker)
    assert len(messages) == 1, "the SQL prompt is expected to be one message"
    prefix, suffix = messages[0].content.split(marker)
    return prefix, suffix


def main() -> int:
    parser = argparse.ArgumentParser(description="Render prompt/completion pairs.")
    parser.add_argument("--data", default="finetune/data")
    args = parser.parse_args()

    prefix, suffix = render_prompt()
    data = Path(args.data)
    (data / "prompt_prefix.txt").write_text(prefix)
    (data / "prompt_suffix.txt").write_text(suffix)

    for split in ("train", "val"):
        source = data / f"{split}.jsonl"
        target = data / f"{split}_prompted.jsonl"
        lines = []
        for line in source.read_text().splitlines():
            pair = json.loads(line)
            lines.append(json.dumps({
                "user": prefix + pair["question"] + suffix,
                "sql": pair["sql"].strip(),
            }))
        target.write_text("\n".join(lines) + "\n")
        print(f"{target}: {len(lines)} examples")

    example = prefix + "How many admissions were there for each hospital?" + suffix
    print(f"\nprompt length: {len(example)} chars, "
          f"~{len(example) // 4} tokens (the schema is most of it)")
    print("\n--- first 400 chars of the rendered prompt ---")
    print(example[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
