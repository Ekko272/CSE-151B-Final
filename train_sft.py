"""LoRA supervised fine-tuning of Qwen3-4B-Thinking on the distilled dataset.

Trains a LoRA adapter on ``sft_data.jsonl`` (conversational format produced by
``build_sft_data.py``), then optionally merges the adapter into the base weights
so the result can be served directly by vLLM.

Single-GPU by design (a 4B model + LoRA fits comfortably on one A100-80GB); set
CUDA_VISIBLE_DEVICES to pick the device. Example::

    CUDA_VISIBLE_DEVICES=0 python train_sft.py \
        --data sft_data.jsonl --out qwen3-4b-ft

Outputs:
    <out>/adapter        LoRA adapter (PEFT)
    <out>-merged/        full merged model (if --merge, default on)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sft_data.jsonl")
    p.add_argument("--out", default="qwen3-4b-ft")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=3072)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--no-merge", action="store_true",
                   help="skip merging the adapter into the base weights")
    args = p.parse_args()

    adapter_dir = str(Path(args.out) / "adapter")
    merged_dir = f"{args.out}-merged"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = load_dataset("json", data_files=args.data, split="train")
    print(f"Loaded {len(train_ds)} training examples.")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    sft_config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        packing=False,
        dataset_num_proc=1,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=lora,
    )

    trainer.train()
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to '{adapter_dir}'.")

    if not args.no_merge:
        # Reload base in bf16 and merge the adapter for vLLM serving.
        from peft import PeftModel

        del model, trainer
        torch.cuda.empty_cache()

        base = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16,
        )
        merged = PeftModel.from_pretrained(base, adapter_dir)
        merged = merged.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        print(f"Saved merged model to '{merged_dir}'.")


if __name__ == "__main__":
    main()
