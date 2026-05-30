"""Offline held-out evaluation: fine-tuned vs base model.

There is no labeled eval set for the competition (``private.jsonl`` has no
answers), so we carve a held-out set out of NuminaMath-CoT that is *disjoint*
from the SFT training data (excluded by problem-text hash), and score the
model's boxed answer against the dataset's gold boxed answer.

This gives an offline base-vs-FT signal on free-form math reasoning before we
spend a leaderboard submission. It is a proxy (NuminaMath is competition math,
not the stats-heavy private set), but a useful one for catching regressions.

Usage::

    # build the held-out set once (cached to held_out_eval.jsonl)
    python eval_offline.py --build --n 200

    # evaluate a model (reuses cached held-out set)
    MODEL_ID=Qwen/Qwen3-4B-Thinking-2507 CUDA_VISIBLE_DEVICES=1 \
        python eval_offline.py --tag base
    MODEL_ID=qwen3-4b-ft-merged CUDA_VISIBLE_DEVICES=1 \
        python eval_offline.py --tag ft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from run_inference import build_prompt, extract_boxed_text, vote_free

DATASET_ID = "AI-MO/NuminaMath-CoT"
HELDOUT_PATH = "held_out_eval.jsonl"
RESULTS_PATH = "eval_results.jsonl"

MIN_SOL_CHARS = 120
MAX_SOL_CHARS = 6000
# Keep gold answers short, unambiguous, and automatically scoreable. We skip
# proofs and relational/definitional "answers" (which can't be string-matched)
# so the proxy signal isn't drowned in un-scoreable noise.
MAX_GOLD_CHARS = 30


def _is_scoreable(problem: str, gold: str) -> bool:
    pl = problem.lower()
    if "prove" in pl or "show that" in pl:
        return False
    bad = ["<", ">", "\\geq", "\\leq", "\\subset", "f(x)", "f (x)", "\\in"]
    if any(tok in gold for tok in bad):
        return False
    # A bare "x = ..." assignment is fine (we strip the LHS later), but reject
    # answers that are full prose sentences or systems with multiple "=".
    if gold.count("=") > 1:
        return False
    return True


def _train_hashes(sft_path: str) -> set[str]:
    """md5 of every training problem so the held-out set stays disjoint."""
    hashes: set[str] = set()
    if not Path(sft_path).exists():
        return hashes
    with open(sft_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)["messages"]
            user = next((m["content"] for m in msgs if m["role"] == "user"), "")
            # Undo the USER_SUFFIX appended in build_sft_data.py.
            problem = user.split("\n\nReturn the final answer")[0].strip()
            hashes.add(hashlib.md5(problem.encode("utf-8")).hexdigest())
    return hashes


def build_heldout(n: int, out: str, sft_path: str, scan_limit: int = 400_000) -> int:
    from datasets import load_dataset

    train_hashes = _train_hashes(sft_path)
    print(f"Excluding {len(train_hashes)} training problems by hash.")
    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    kept, scanned = 0, 0
    with open(out, "w", encoding="utf-8") as f:
        for row in ds:
            scanned += 1
            if scanned > scan_limit or kept >= n:
                break
            problem = (row.get("problem") or "").strip()
            solution = (row.get("solution") or "").strip()
            if not problem or not solution:
                continue
            if r"\boxed{" not in solution:
                continue
            gold = extract_boxed_text(solution)
            if not gold or len(gold) > MAX_GOLD_CHARS:
                continue
            if not (MIN_SOL_CHARS <= len(solution) <= MAX_SOL_CHARS):
                continue
            if not _is_scoreable(problem, gold):
                continue
            key = hashlib.md5(problem.encode("utf-8")).hexdigest()
            if key in train_hashes:
                continue
            f.write(json.dumps(
                {"problem": problem, "gold": gold}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"Wrote {kept} held-out examples to '{out}' (scanned {scanned}).")
    return kept


# ── Answer equivalence ────────────────────────────────────────────────────────
def _strip_wrapper(s: str, cmd: str) -> str:
    """Strip a LaTeX wrapper like \\text{...} / \\textbf{...} (brace-balanced)."""
    out, i = [], 0
    token = "\\" + cmd + "{"
    while i < len(s):
        if s[i:i + len(token)] == token:
            depth, j = 1, i + len(token)
            while j < len(s) and depth > 0:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                j += 1
            out.append(s[i + len(token):j - 1])
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _normalize(s: str) -> str:
    s = s.strip()
    for cmd in ("textbf", "textrm", "textsf", "mathrm", "mathbf", "text", "mbox"):
        s = _strip_wrapper(s, cmd)
    # MCQ-style "(C) 57" -> "57" (drop the label when a value follows);
    # bare "(C)" -> "C".
    m = re.match(r"^\(([A-J])\)\s*(.*)$", s)
    if m:
        s = m.group(2) if m.group(2).strip() else m.group(1)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("$", "").replace("\\$", "")
    s = s.replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.rstrip(".")
    # strip a leading "x=" / "y=" style assignment
    if "=" in s and len(s.split("=")) == 2:
        s = s.split("=")[-1]
    s = s.replace("^\\circ", "").replace("\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\%", "").rstrip("%")
    return s


def _to_float(s: str):
    # \frac{a}{b} -> a/b
    m = re.match(r"^-?\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}$", s)
    if m:
        try:
            val = float(m.group(1)) / float(m.group(2))
            return -val if s.startswith("-") else val
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        pass
    m = re.match(r"^(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)$", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except Exception:
            return None
    return None


def answers_equiv(pred: str, gold: str) -> bool:
    if not pred:
        return False
    p, g = _normalize(pred), _normalize(gold)
    if p == g:
        return True
    pf, gf = _to_float(p), _to_float(g)
    if pf is not None and gf is not None:
        return abs(pf - gf) < 1e-6
    # symbolic fallback
    try:
        from sympy import simplify
        from sympy.parsing.latex import parse_latex
        ep, eg = parse_latex(pred), parse_latex(gold)
        if simplify(ep - eg) == 0:
            return True
    except Exception:
        pass
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="(re)build held-out set")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sft", default="sft_data.jsonl")
    ap.add_argument("--heldout", default=HELDOUT_PATH)
    ap.add_argument("--tag", default="model", help="label for this run's results")
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--eval-only", action="store_true",
                    help="only build the held-out set, do not load a model")
    args = ap.parse_args()

    if args.build or not Path(args.heldout).exists():
        build_heldout(args.n, args.heldout, args.sft)
    if args.eval_only:
        return

    examples = [json.loads(l) for l in open(args.heldout, encoding="utf-8") if l.strip()]
    print(f"Evaluating {len(examples)} held-out examples.")

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B-Thinking-2507")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.pad_token = tok.eos_token

    def render(system: str, user: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)

    print(f"Loading '{model_id}' with vLLM (INT8/bitsandbytes)...")
    llm = LLM(
        model=model_id,
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        tensor_parallel_size=1,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        trust_remote_code=True,
        max_num_seqs=256,
        max_num_batched_tokens=32768,
    )

    prompts, index = [], []
    for i, ex in enumerate(examples):
        system, user = build_prompt(ex["problem"], None)  # free-form path
        rp = render(system, user)
        prompts.extend([rp] * args.votes)
        index.extend([i] * args.votes)

    params = SamplingParams(
        max_tokens=args.max_tokens, temperature=0.5, top_p=0.9, top_k=40,
        min_p=0.0, repetition_penalty=1.02,
    )
    outs = llm.generate(prompts, sampling_params=params)
    texts = [o.outputs[0].text.strip() for o in outs]

    cands: dict[int, list[str]] = {i: [] for i in range(len(examples))}
    for idx, t in zip(index, texts):
        cands[idx].append(t)

    correct = 0
    details = []
    for i, ex in enumerate(examples):
        voted = vote_free(cands[i])
        pred = extract_boxed_text(voted)
        ok = answers_equiv(pred, ex["gold"])
        correct += int(ok)
        details.append({"gold": ex["gold"], "pred": pred, "ok": ok})

    acc = correct / len(examples) if examples else 0.0
    print(f"\n=== {args.tag}: {correct}/{len(examples)} = {acc:.4f} accuracy ===")
    with open(RESULTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": args.tag, "model": model_id,
            "n": len(examples), "correct": correct, "accuracy": acc,
            "votes": args.votes, "max_tokens": args.max_tokens,
        }) + "\n")
    Path(f"eval_details_{args.tag}.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in details),
        encoding="utf-8")


if __name__ == "__main__":
    main()
