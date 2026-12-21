"""How long are iLLaDA's GSM8K answers? (one GPU, ~15 min; decides EXP*_NEW_TOKENS for iLLaDA)

iLLaDA-8B-Instruct writes a <think> ... </think> reasoning part before its answer, and its
authors evaluate GSM8K with up to 2048 generated tokens and blocks of 32 (arXiv 2606.25331).
LLaDA's setting (256 tokens) cut its smoke-test answers off mid-thought (1/3 correct).
This probe generates the first N GSM8K answers with a long budget (Fast-dLLM DualCache,
threshold 0.9, blocks of 32: fast, and Fast-dLLM's own decoding) and reports where each
answer ends (first EOS), where </think> closes, and the accuracy.

Run from dasr_experiments/:  CUDA_VISIBLE_DEVICES=0 python experiments/illada_length_probe.py [--n 20 --tokens 1024]
-> outputs/illada_length_probe/answers.jsonl, summary.json (also printed)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from exp10_common import describe  # noqa: E402
from exp10d_gsm8k_refresh import gsm8k_score, load_cases  # noqa: E402
from src.fastdllm_split import kv_generate  # noqa: E402
from src.illada_support import ILLADA_EOS_ID, load_illada_fastdllm  # noqa: E402
from src.llada_cache_ext import llada_prepare_input  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.9)
    a = ap.parse_args()
    out = ROOT / "outputs" / "illada_length_probe"
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_illada_fastdllm(device="cuda:0")
    dev = next(model.parameters()).device
    think_end = tok.encode("</think>", add_special_tokens=False)
    rows = []
    with (out / "answers.jsonl").open("w") as fh:
        for c in load_cases(n=a.n, start=0):
            ids, _ = llada_prepare_input(tok, c["prompt"], dev)
            r = kv_generate(model, "illada", tok, ids, a.tokens, a.block, 42, cache="dual",
                            decode="threshold", threshold=a.threshold, temperature=0.0)
            g = r["generated_ids"].tolist()
            n_ans = next((i for i, t in enumerate(g) if t == ILLADA_EOS_ID), len(g))
            te = next((i + len(think_end) for i in range(len(g) - len(think_end) + 1)
                       if g[i:i + len(think_end)] == think_end), None)
            text = describe(tok, r["generated_ids"])["text"]
            sc = gsm8k_score(c, text)
            row = {"case_id": c["case_id"], "answer_tokens": n_ans, "think_end_token": te,
                   "finished": n_ans < len(g), "ok": bool(sc["ok"]),
                   "extracted": sc.get("extracted"), "gold": c["gold_answer"],
                   "steps": r["n_steps"], "seconds": r["ms"] / 1e3, "text": text}
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            print(f"{c['case_id']}: answer {n_ans} tokens (</think> at {te}), ok={row['ok']}, "
                  f"{row['steps']} steps, {row['seconds']:.1f} s", flush=True)
    lens = torch.tensor([r["answer_tokens"] for r in rows], dtype=torch.float)
    summary = {
        "n": len(rows), "budget_tokens": a.tokens, "block": a.block, "threshold": a.threshold,
        "accuracy": sum(r["ok"] for r in rows) / len(rows),
        "finished_within_budget": sum(r["finished"] for r in rows),
        "think_closed": sum(r["think_end_token"] is not None for r in rows),
        "answer_tokens_median": float(lens.median()), "answer_tokens_max": float(lens.max()),
        "answer_tokens_p90": float(lens.quantile(0.9)),
        "share_within": {str(L): float((lens <= L).float().mean())
                         for L in (256, 384, 512, 640, 768, 1024)},
        "accuracy_if_within": {str(L): sum(r["ok"] and r["answer_tokens"] <= L for r in rows)
                               / len(rows) for L in (256, 384, 512, 640, 768, 1024)},
        "mean_seconds": sum(r["seconds"] for r in rows) / len(rows),
        "mean_steps": sum(r["steps"] for r in rows) / len(rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
