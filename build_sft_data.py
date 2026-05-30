"""Build a supervised fine-tuning dataset from NuminaMath-CoT.

NuminaMath-CoT already ships verified chain-of-thought solutions whose final
answer is wrapped in ``\\boxed{...}``, so we can distill directly from it without
a separate teacher model. This script streams the dataset (no full download),
keeps only clean solutions with a parseable boxed answer that fit our token
budget, and writes chat-formatted examples to ``sft_data.jsonl``.

Each output line is::

    {"messages": [
        {"role": "system",    "content": ...},
        {"role": "user",      "content": <problem + boxed-answer instruction>},
        {"role": "assistant", "content": <full CoT solution>}
    ]}

Usage::

    python build_sft_data.py --n 3000 --out sft_data.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

DATASET_ID = "AI-MO/NuminaMath-CoT"
MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"

# Mirrors the free-form system prompt used at inference time so the student
# learns to answer under the same instruction distribution.
SYSTEM_PROMPT = (
    "You are an IMO-level mathematician and verifier. "
    "Think carefully, but keep internal reasoning concise. "
    "Output the final result in exactly one LaTeX box: \\boxed{...}."
)

USER_SUFFIX = (
    "\n\nReturn the final answer in exactly one \\boxed{...}."
)


def extract_boxed_text(text: str) -> str:
    """Return the content of the last brace-balanced ``\\boxed{...}`` (or "")."""
    results = []
    i = 0
    while i < len(text):
        if text[i:i + 7] == r"\boxed{":
            depth, start = 1, i + 7
            j = start
            while j < len(text) and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            results.append(text[start:j - 1])
            i = j
        else:
            i += 1
    return results[-1].strip() if results else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3000,
                        help="number of examples to write")
    parser.add_argument("--out", type=str, default="sft_data.jsonl")
    parser.add_argument("--max-tokens", type=int, default=3072,
                        help="drop examples whose full chat exceeds this many tokens")
    parser.add_argument("--min-sol-chars", type=int, default=120)
    parser.add_argument("--max-sol-chars", type=int, default=6000)
    parser.add_argument("--scan-limit", type=int, default=200_000,
                        help="max raw rows to scan before stopping")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    out_path = Path(args.out)
    seen: set[str] = set()
    kept = 0
    scanned = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            scanned += 1
            if scanned > args.scan_limit:
                break

            problem = (row.get("problem") or "").strip()
            solution = (row.get("solution") or "").strip()
            if not problem or not solution:
                continue

            # Require a clean, parseable boxed final answer.
            if r"\boxed{" not in solution:
                continue
            if not extract_boxed_text(solution):
                continue

            # Length sanity filters.
            if not (args.min_sol_chars <= len(solution) <= args.max_sol_chars):
                continue

            # Dedupe on problem text.
            key = hashlib.md5(problem.encode("utf-8")).hexdigest()
            if key in seen:
                continue

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": problem + USER_SUFFIX},
                {"role": "assistant", "content": solution},
            ]

            # Enforce token budget against the real chat template.
            try:
                n_tok = len(tokenizer.apply_chat_template(messages, tokenize=True))
            except Exception:
                continue
            if n_tok > args.max_tokens:
                continue

            seen.add(key)
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 250 == 0:
                print(f"kept {kept}/{args.n} (scanned {scanned})", flush=True)
            if kept >= args.n:
                break

    print(f"Done. Wrote {kept} examples to '{out_path}' (scanned {scanned} rows).")


if __name__ == "__main__":
    main()
