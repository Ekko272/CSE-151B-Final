# CSE 151B Spring 2026 — Math Reasoning Competition

End-to-end inference pipeline for the private math-reasoning test set
(`private.jsonl`). The whole pipeline is exposed through a single entry point,
[`run_inference()`](run_inference.py), which loads the model, runs inference,
applies all post-processing, and writes the final submission CSV.

## Approach

- **Model:** [`Qwen/Qwen3-4B-Thinking-2507`](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507),
  **fine-tuned by us** with LoRA and then merged to a standalone checkpoint
  (`qwen3-4b-ft-merged`).
- **Fine-tuning (distillation):** we distilled verified chain-of-thought
  solutions from [`AI-MO/NuminaMath-CoT`](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT)
  — each solution already ends in a parseable `\boxed{...}`, so no separate
  teacher model is needed. See [`build_sft_data.py`](build_sft_data.py)
  (streams, filters to clean boxed solutions within a token budget, dedupes,
  chat-formats → `sft_data.jsonl`, 3000 examples) and
  [`train_sft.py`](train_sft.py) (LoRA r=16/α=32, 2 epochs, lr 2e-4, bf16,
  merged for vLLM serving).
- **Serving:** [vLLM](https://github.com/vllm-project/vllm) with on-the-fly
  **INT8 quantization** via `bitsandbytes` (`load_format="bitsandbytes"`),
  which roughly halves GPU memory use vs. BF16.
- **Prompting:** two system prompts (one for multiple-choice, one for
  free-form). MCQ answers must be a single boxed capital letter. Free-form
  prompts state the exact number of `[ANS]` blanks and require that many
  comma-separated values inside one `\boxed{...}`.
- **Self-consistency:** each question is sampled multiple times and aggregated
  by majority vote.
  - MCQ: 5 samples, majority vote on the boxed letter (`temperature=0.2`).
  - Free-form: 3 samples (`temperature=0.5`). Single-answer questions vote on
    the boxed string; **multi-answer questions vote per answer position**
    across the samples that produced the right number of sub-answers, which
    recovers the full answer even when no single sample got every blank right
    (the grader requires *all* sub-answers to be correct).
- **Post-processing:** brace-balanced `\boxed{...}` extraction, MCQ letter
  extraction (with a fallback that appends `\boxed{LETTER}`), depth-aware
  comma splitting for multi-answer boxes, and majority voting. All of this is
  packed inside `run_inference()`.
- **Output:** `submission.csv` with header `id,response`, fully quoted/escaped
  (`csv.QUOTE_ALL`). The `response` field contains the **complete** model
  output (chain-of-thought + final boxed answer), and every `id` in
  `private.jsonl` gets exactly one row.

## Results (offline validation)

The private set has no public labels, so we built a held-out eval disjoint from
the SFT training data (carved from NuminaMath-CoT, excluded by problem-text
hash; see [`eval_offline.py`](eval_offline.py)) and scored boxed answers with a
math-equivalence checker (`held_out_eval.jsonl`, 200 problems):

| Model | Held-out accuracy |
|---|---|
| Base `Qwen3-4B-Thinking-2507` | 0.40 |
| **Fine-tuned (ours)** | **0.555** |

The base model's 0.40 closely matches its ~0.38 public-leaderboard score,
which validates the proxy.

## Hardware & runtime

- **GPU used:** 1× **NVIDIA A100-SXM4-80GB** (`tensor_parallel_size=1`).
- **Approximate inference time:** ~12–20 minutes for the full private set
  (943 questions) with the self-consistency settings above (5 votes for MCQ,
  3 for free-form, `max_tokens=2048`). Fine-tuning took ~30 min on one A100.

> To run on more GPUs, change `TENSOR_PARALLEL_SIZE` and `GPU_IDS` at the top of
> [`run_inference.py`](run_inference.py).

## Model weights

The fine-tuned model is published on the HuggingFace Hub
([`Ekkoliu/qwen3-4b-ft-merged`](https://huggingface.co/Ekkoliu/qwen3-4b-ft-merged))
and referenced by `MODEL_ID` inside `run_inference.py`:

```
MODEL_ID = "Ekkoliu/qwen3-4b-ft-merged"
```

No manual directory placement is required — vLLM downloads the model from the
Hub on first run and caches it under `~/.cache/huggingface/`. To reproduce the
weights from scratch instead:

```bash
python build_sft_data.py --n 3000 --out sft_data.jsonl
CUDA_VISIBLE_DEVICES=0 python train_sft.py --data sft_data.jsonl --out qwen3-4b-ft
# -> qwen3-4b-ft/adapter (LoRA) and qwen3-4b-ft-merged/ (merged, vLLM-ready)
# Or, if you already have the adapter, just re-merge (no retraining):
python merge_adapter.py --adapter qwen3-4b-ft/adapter --out qwen3-4b-ft-merged
```

## Setup

Requires a CUDA-capable GPU and Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## How to reproduce results

Make sure `private.jsonl` is in the repo root (or under `./data/`), then run:

```bash
python run_inference.py
```

or from Python / a notebook:

```python
from run_inference import run_inference

run_inference()                       # uses private.jsonl -> submission.csv
```

You can point at a different checkpoint without editing the file:

```bash
MODEL_ID=qwen3-4b-ft-merged CUDA_VISIBLE_DEVICES=0 python run_inference.py
```

This single call performs the full pipeline (load model → batched inference →
voting/post-processing → CSV export) and writes `submission.csv`.

## Reproducibility notes

All hyperparameters in [`run_inference.py`](run_inference.py) are the final
values used for our submission (model id, quantization, `max_tokens`, vote
counts, temperatures, `top_p`/`top_k`, repetition penalty, and vLLM engine
settings). Because decoding is stochastic, exact strings vary between runs, but
overall accuracy is stable.

## Repository layout

| File | Description |
|---|---|
| `run_inference.py` | Single entry point — the full pipeline end-to-end. |
| `build_sft_data.py` | Build the SFT dataset (distill NuminaMath-CoT). |
| `train_sft.py` | LoRA fine-tune + merge the model. |
| `eval_offline.py` | Held-out offline eval (base vs fine-tuned). |
| `requirements.txt` | Python dependencies. |
| `private.jsonl` | Private test set (questions only). |
| `sample_submission.csv` | Example of the expected submission format. |
