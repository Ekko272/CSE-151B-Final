"""Re-merge the trained LoRA adapter into the base model (no retraining).

Use this to regenerate the merged checkpoint when the on-disk merged model is
missing/corrupt but the LoRA adapter (``qwen3-4b-ft/adapter``) is intact.

    python merge_adapter.py \
        --adapter qwen3-4b-ft/adapter \
        --out qwen3-4b-ft-merged-fresh

This loads the base weights, applies the adapter, ``merge_and_unload()``s, and
saves a standalone vLLM-ready checkpoint plus tokenizer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "Qwen/Qwen3-4B-Thinking-2507"


def resolve_base(adapter_dir: str, override: str | None) -> str:
    if override:
        return override
    cfg = Path(adapter_dir) / "adapter_config.json"
    if cfg.exists():
        base = json.loads(cfg.read_text()).get("base_model_name_or_path")
        if base:
            return base
    return DEFAULT_BASE


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="qwen3-4b-ft/adapter")
    p.add_argument("--out", default="qwen3-4b-ft-merged-fresh")
    p.add_argument("--base", default=None,
                   help="override base model id (defaults to adapter_config)")
    args = p.parse_args()

    base_id = resolve_base(args.adapter, args.base)
    print(f"Base model : {base_id}")
    print(f"Adapter    : {args.adapter}")
    print(f"Output dir : {args.out}")

    print("Loading base model (bf16)...")
    base = AutoModelForCausalLM.from_pretrained(
        base_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    print("Applying LoRA adapter...")
    model = PeftModel.from_pretrained(base, args.adapter)

    print("Merging adapter into base weights...")
    model = model.merge_and_unload()

    print("Saving merged model...")
    model.save_pretrained(args.out, safe_serialization=True)

    # Prefer tokenizer files shipped with the adapter; fall back to base.
    tok_src = args.adapter if (Path(args.adapter) / "tokenizer.json").exists() else base_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.save_pretrained(args.out)

    print(f"Done. Merged model written to '{args.out}'.")


if __name__ == "__main__":
    main()
