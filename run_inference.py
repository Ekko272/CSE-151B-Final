"""Single entry point for the CSE 151B Math Reasoning Competition.

Calling ``run_inference()`` performs the full pipeline end-to-end:

1. Loads the base model (Qwen3-4B-Thinking-2507) with vLLM + INT8 (bitsandbytes).
2. Builds type-specific prompts for every problem in ``private.jsonl``.
3. Runs self-consistency inference (multiple samples + majority vote).
4. Applies all post-processing (boxed-answer extraction, MCQ letter voting,
   per-position majority voting for multi-``[ANS]`` free-form questions, and
   guaranteeing a ``\\boxed{...}`` is present in every trace).
5. Writes the final submission CSV (``id,response`` with full CSV quoting).

We **fine-tuned** Qwen3-4B-Thinking-2507 with LoRA (then merged) on chain-of-
thought solutions distilled from NuminaMath-CoT; see ``build_sft_data.py`` and
``train_sft.py``. The merged model is served via vLLM. Set ``MODEL_ID`` to a
local path or HuggingFace Hub id to override the default.

Usage
-----
    python run_inference.py
    # or, from Python / a notebook:
    from run_inference import run_inference
    run_inference()
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Optional

# Our fine-tuned (LoRA-merged) checkpoint, published on the HuggingFace Hub so
# graders can load it directly (vLLM downloads + caches it on first run).
# Override at runtime with the MODEL_ID env var (e.g. a local path).
MODEL_ID = os.environ.get("MODEL_ID", "Ekkoliu/qwen3-4b-ft-merged")
# Run on a single GPU (e.g. 1x NVIDIA A100).
GPU_IDS = "0"
TENSOR_PARALLEL_SIZE = 1           # number of GPUs to shard the model across
DATA_PATH = "private.jsonl"
SUBMISSION_PATH = "submission.csv"
MAX_TOKENS = 2048

# Self-consistency settings (higher = potentially better accuracy, slower).
MCQ_VOTES = 5
FREE_VOTES = 3

# Sampling parameters per question type.
MCQ_SAMPLING = dict(temperature=0.2, top_p=0.9, top_k=20)
FREE_SAMPLING = dict(temperature=0.5, top_p=0.9, top_k=40)
REPETITION_PENALTY = 1.02

# vLLM engine settings.
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = 8192
MAX_NUM_SEQS = 256
MAX_NUM_BATCHED_TOKENS = 32768

SYSTEM_PROMPT_MATH = (
    "You are an IMO-level mathematician and verifier. "
    "Think carefully, but keep internal reasoning concise. "
    "For free-response items, every [ANS] placeholder must be answered in order. "
    "Output the final result in exactly one LaTeX box: \\boxed{...}. "
    "If multiple answers are required, separate them by commas in the same order as [ANS]."
)

SYSTEM_PROMPT_MCQ = (
    "You are an IMO-level mathematician and verifier. "
    "Solve the problem, compare all options, and choose one best option. "
    "Output exactly one boxed capital letter only, e.g. \\boxed{C}."
)


def count_ans(question: str) -> int:
    """Number of ``[ANS]`` placeholders (i.e. how many answers are required)."""
    return question.count("[ANS]")


def build_prompt(question: str, options: Optional[list]) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for a single question."""
    if options:
        labels = [chr(65 + i) for i in range(len(options))]
        opts_text = "\n".join(
            f"{lbl}. {opt.strip()}" for lbl, opt in zip(labels, options)
        )
        user_prompt = (
            f"{question}\n\n"
            f"Answer choices:\n{opts_text}\n\n"
            "Return exactly one choice letter in \\boxed{LETTER}."
        )
        return SYSTEM_PROMPT_MCQ, user_prompt

    n_ans = count_ans(question)
    if n_ans >= 2:
        instruction = (
            f"This problem has {n_ans} blanks marked [ANS]. Provide exactly "
            f"{n_ans} answers, one for each [ANS] in order, inside a single "
            "\\boxed{...} separated by commas (e.g. \\boxed{a, b, c}). "
            "Give plain values with no labels and no thousands separators."
        )
    else:
        instruction = "Return the final answer in exactly one \\boxed{...}."
    user_prompt = f"{question}\n\n{instruction}"
    return SYSTEM_PROMPT_MATH, user_prompt


# ── Answer extraction / post-processing ───────────────────────────────────────
def extract_all_boxed(text: str) -> list[str]:
    """Return the contents of every ``\\boxed{...}`` in order (brace-balanced)."""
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
            results.append(text[start:j - 1].strip())
            i = j
        else:
            i += 1
    if not results:
        results = [m.strip() for m in re.findall(r"\\boxed\{([^{}]*)\}", text)]
    return results


def extract_boxed_text(text: str) -> str:
    """Extract the content of the last ``\\boxed{...}`` (brace-balanced)."""
    results = extract_all_boxed(text)
    return results[-1] if results else ""


def free_answer_parts(text: str, n_ans: int) -> list[str]:
    """Best-effort list of sub-answers for a free-form trace.

    Handles the two formats the model actually produces for multi-answer
    questions: (a) one box with comma-separated values, or (b) one separate
    ``\\boxed{}`` per sub-answer. Returns ``[]`` if nothing parseable.
    """
    boxes = extract_all_boxed(text)
    if not boxes:
        return []
    if n_ans >= 2 and len(boxes) == n_ans:
        return boxes
    # Otherwise treat the last box as the answer (possibly comma-joined).
    return split_top_level(boxes[-1])


def split_top_level(s: str) -> list[str]:
    """Split ``s`` on commas that sit at brace/paren/bracket depth 0.

    Keeps grouped sub-answers like ``(2, 1)`` or ``\\{1,2\\}`` intact so a
    multi-answer box such as ``(2, 1), 3`` splits into ``["(2, 1)", "3"]``.
    """
    parts, buf, depth = [], [], 0
    openers, closers = "([{", ")]}"
    for ch in s:
        if ch in openers:
            depth += 1
        elif ch in closers:
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def replace_last_boxed(text: str, new_content: str) -> str:
    """Replace the content of the last ``\\boxed{...}`` in ``text``.

    Falls back to appending a fresh box if none is found.
    """
    last_start = text.rfind(r"\boxed{")
    if last_start == -1:
        return text + f"\n\\boxed{{{new_content}}}"
    depth, j = 1, last_start + 7
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[:last_start] + f"\\boxed{{{new_content}}}" + text[j:]


def extract_letter(text: str) -> str:
    """Extract the chosen MCQ letter (A–J) from a response trace."""
    boxed = extract_boxed_text(text).strip().upper()
    m = re.search(r"\b([A-J])\b", boxed)
    if m:
        return m.group(1)
    matches = re.findall(r"\b([A-J])\b", text.upper())
    return matches[-1] if matches else ""


# ── Data loading / saving ─────────────────────────────────────────────────────
def load_dataset(data_path: str) -> list[dict]:
    path = Path(data_path)
    if not path.exists():
        # Fall back to a ``data/`` subfolder if the file isn't in the root.
        alt = Path("data") / path.name
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(
                f"Could not find dataset at '{data_path}' or '{alt}'."
            )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_submission(rows: list[tuple], submission_path: str) -> None:
    """Write the ``id,response`` CSV with full quoting/escaping."""
    out = Path(submission_path)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "response"])
        for item_id, resp in rows:
            writer.writerow([item_id, resp])


# Voting / aggregation
def vote_mcq(candidates: list[str]) -> str:
    """Majority-vote the MCQ letter and return a trace that ends in a box."""
    letters = [extract_letter(c) for c in candidates if extract_letter(c)]
    if not letters:
        return candidates[0] if candidates else ""
    best_letter = Counter(letters).most_common(1)[0][0]
    best_response = next(
        (c for c in candidates if extract_letter(c) == best_letter),
        candidates[0],
    )
    # Guarantee a boxed letter is present in the final trace.
    if not extract_letter(extract_boxed_text(best_response)):
        best_response += f"\n\\boxed{{{best_letter}}}"
    return best_response


def vote_free(candidates: list[str], n_ans: int = 1) -> str:
    """Majority-vote the boxed answer for a free-form question.

    For single-answer questions this is a plain majority vote on the boxed
    string. For multi-answer questions (``n_ans >= 2``) we vote **per answer
    position** across the candidates that produced the right number of
    comma-separated sub-answers, which recovers the correct full answer even
    when no single sample got every blank right (and the grader requires *all*
    sub-answers to be correct).
    """
    boxed = [extract_boxed_text(c) for c in candidates if extract_boxed_text(c)]
    if not boxed:
        return candidates[0] if candidates else ""

    if n_ans >= 2:
        # Candidates that yield exactly n_ans sub-answers (whether the model
        # used one comma box or one box per blank).
        well_formed = [
            (c, parts)
            for c in candidates
            if len(parts := free_answer_parts(c, n_ans)) == n_ans
        ]
        if well_formed:
            voted = [
                Counter(parts[pos] for _, parts in well_formed).most_common(1)[0][0]
                for pos in range(n_ans)
            ]
            voted_str = ", ".join(voted)
            base = next(
                (c for c, parts in well_formed if parts == voted),
                well_formed[0][0],
            )
            # Always end the trace with ONE combined box so extraction is
            # unambiguous regardless of how the model formatted its answers.
            return base + f"\n\nFinal answers: \\boxed{{{voted_str}}}"
        # No well-formed candidate: fall through to whole-string voting.

    best_boxed = Counter(boxed).most_common(1)[0][0]
    return next(
        (c for c in candidates if extract_boxed_text(c) == best_boxed),
        candidates[0],
    )


# Main pipeline
def run_inference(
    data_path: str = DATA_PATH,
    submission_path: str = SUBMISSION_PATH,
    model_id: str = MODEL_ID,
) -> str:
    """Run the full pipeline and write the submission CSV.

    Returns the path to the written submission CSV.
    """
    # Configure the GPU / vLLM environment before importing heavy deps.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", GPU_IDS)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    data = load_dataset(data_path)
    n_mcq = sum(bool(d.get("options")) for d in data)
    n_free = len(data) - n_mcq
    print(f"Loaded {len(data)} questions ({n_mcq} MCQ, {n_free} free-form)")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    def render_chat_prompt(system: str, user: str) -> str:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    print(
        f"Loading model '{model_id}' with vLLM (INT8 / bitsandbytes), "
        f"tensor_parallel_size={TENSOR_PARALLEL_SIZE}..."
    )
    llm = LLM(
        model=model_id,
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_prefix_caching=True,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN,
        trust_remote_code=True,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
    )
    print("Model loaded.")

    # Build flat, batched prompt lists for each question type. Each question's
    # prompt is repeated `*_VOTES` times so vLLM can sample them all in one
    # scheduled pass (functionally identical to looping, much faster).
    mcq_prompts, mcq_index = [], []   # mcq_index[k] -> position in `data`
    free_prompts, free_index = [], []
    for idx, item in enumerate(data):
        system, user = build_prompt(item["question"], item.get("options"))
        prompt = render_chat_prompt(system, user)
        if item.get("options"):
            mcq_prompts.extend([prompt] * MCQ_VOTES)
            mcq_index.extend([idx] * MCQ_VOTES)
        else:
            free_prompts.extend([prompt] * FREE_VOTES)
            free_index.extend([idx] * FREE_VOTES)

    def generate(prompts, sampling):
        if not prompts:
            return []
        params = SamplingParams(
            max_tokens=MAX_TOKENS,
            min_p=0.0,
            repetition_penalty=REPETITION_PENALTY,
            **sampling,
        )
        outputs = llm.generate(prompts, sampling_params=params)
        return [out.outputs[0].text.strip() for out in outputs]

    print("Generating MCQ responses...")
    mcq_texts = generate(mcq_prompts, MCQ_SAMPLING)
    print("Generating free-form responses...")
    free_texts = generate(free_prompts, FREE_SAMPLING)

    # Regroup generations per question.
    candidates_by_idx: dict[int, list[str]] = {i: [] for i in range(len(data))}
    for idx, text in zip(mcq_index, mcq_texts):
        candidates_by_idx[idx].append(text)
    for idx, text in zip(free_index, free_texts):
        candidates_by_idx[idx].append(text)

    # Vote / post-process and collect (id, response).
    rows: list[tuple] = []
    for idx, item in enumerate(data):
        candidates = candidates_by_idx[idx]
        if item.get("options"):
            response = vote_mcq(candidates)
        else:
            response = vote_free(candidates, n_ans=count_ans(item["question"]))
        rows.append((item["id"], response))

    write_submission(rows, submission_path)
    print(f"Done. {len(rows)} rows written to '{submission_path}'.")
    return submission_path


if __name__ == "__main__":
    run_inference()
