"""iLLaDA-8B-Instruct smoke test (one GPU, a few minutes). Run BEFORE run_illada.sh's full runs.

Run from dasr1/:  CUDA_VISIBLE_DEVICES=1 python experiments/illada_smoke.py [--n 3]

Checks, each printed as PASS / FAIL / INFO:
  1 load      model + tokenizer at the pinned revision; mask id 5 is <[MASK]>; the chat
              template gives bos + "user\\n" ... bos + "assistant\\n"
  2 sampler   LLaDA's sampler with mask id 5, no cache: GSM8K answers (INFO: accuracy and
              the first answer, to eyeball that the model talks sense)
  3 dllm-cache
              the official Hugging Face-style (Dream) dLLM-Cache hook on iLLaDA (key width
              fixed, src/illada_support.illada_cache_api), refreshing
              every row at every step (Kp=Kr=1, rho=1) = no cache, token for token (PASS
              needed: this is what Exp12A's F_full showed for Dream and LLaDA); and the
              Kp=50/Kr=7 cache runs (INFO)
  4 dual-cache forward
              our port of Fast-dLLM's DualCache (src/illada_support.py):
              a) the patched forward without a cache = iLLaDA's own forward, bit for bit
              b) an in-block forward right after a cached full forward, with the same tokens,
                 = the full forward's logits on that block (up to kernel rounding: max |diff|
                 and argmax agreement are printed; PASS if argmax agrees on >= 90% of the 32
                 rows, FAIL below 50%: wrong positions or a wrong cache land near 0%)
  5 fast-dllm generation
              kv_generate (DualCache, threshold 0.9) on the same questions (INFO: accuracy,
              steps, first answer)
Writes outputs/illada_smoke/report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from exp10_common import describe  # noqa: E402
from exp9b_official_feature_cache_diagnostics import import_official  # noqa: E402
from exp10d_gsm8k_refresh import gsm8k_score, load_cases  # noqa: E402
from src.illada_support import (  # noqa: E402
    ILLADA_MASK_ID, check_dream_hook_compat, enable_dual_cache, illada_cache_api,
    load_illada_model,
)
from src.llada_cache_ext import llada_generate, llada_prepare_input  # noqa: E402

REPORT = {}


def say(key, status, msg):
    REPORT[key] = {"status": status, "msg": msg}
    print(f"[{status}] {key}: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="GSM8K questions")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fastdllm-repo", default="../../Fast-dLLM")
    a = ap.parse_args()
    out = ROOT / "outputs" / "illada_smoke"
    out.mkdir(parents=True, exist_ok=True)

    # 1 load -----------------------------------------------------------------------------
    t0 = time.time()
    model, tok = load_illada_model(device="cuda:0")
    dev = next(model.parameters()).device
    mask_tok = tok.convert_ids_to_tokens(ILLADA_MASK_ID)
    ids, mask = llada_prepare_input(tok, "What is 2+3?", dev)
    head = tok.decode(ids[0])
    ok = mask_tok == "<[MASK]>" and head.startswith("<[BOS]>user\n") and head.endswith(
        "<[BOS]>assistant\n")
    say("1_load", "PASS" if ok else "FAIL",
        f"{time.time() - t0:.0f} s; mask token {mask_tok!r}; prompt {head!r}")

    cases = load_cases(n=a.n, start=0)
    import_official()                        # puts the official dLLM-Cache repo on sys.path
    api = illada_cache_api()                 # its Dream hook, iLLaDA key width
    check_dream_hook_compat(model)
    gen = dict(alg="low_confidence", temperature=0.0, block_length=8, arch="illada",
               capture_trajectory=True, log_confidence=False)

    # 2 + 3 sampler and dLLM-Cache ---------------------------------------------------------
    base_ok = full_same = k50_same = k50_ok = 0
    first = None
    for c in cases:
        ids, mask = llada_prepare_input(tok, c["prompt"], dev)
        base = llada_generate(model, tok, ids, mask, a.tokens, a.tokens, 42, **gen)
        text = describe(tok, base["generated_ids"])["text"]
        base_ok += bool(gsm8k_score(c, text)["ok"])
        first = first or text
        full = llada_generate(model, tok, ids, mask, a.tokens, a.tokens, 42, cache_api=api,
                              policy=("fixed", 1, 1, 1.0), **gen)
        full_same += torch.equal(full["generated_ids"], base["generated_ids"])
        k50 = llada_generate(model, tok, ids, mask, a.tokens, a.tokens, 42, cache_api=api,
                             policy=("fixed", 50, 7, 0.25), **gen)
        k50_same += torch.equal(k50["generated_ids"], base["generated_ids"])
        k50_ok += bool(gsm8k_score(c, describe(tok, k50["generated_ids"])["text"])["ok"])
        print(f"  {c['case_id']}: no cache {base['ms'] / 1e3:.1f} s, full refresh "
              f"{full['ms'] / 1e3:.1f} s, Kp50/Kr7 {k50['ms'] / 1e3:.1f} s", flush=True)
    say("2_sampler", "INFO", f"no-cache accuracy {base_ok}/{len(cases)}; first answer: "
        f"{first[:300]!r}")
    say("3_dllm_cache_full_refresh", "PASS" if full_same == len(cases) else "FAIL",
        f"{full_same}/{len(cases)} answers identical to no cache (must be all)")
    say("3_dllm_cache_k50r7", "INFO", f"accuracy {k50_ok}/{len(cases)}; identical to no "
        f"cache {k50_same}/{len(cases)}")

    # 4 DualCache forward ------------------------------------------------------------------
    ids, _ = llada_prepare_input(tok, cases[0]["prompt"], dev)
    lp, n, blk = int(ids.shape[1]), int(ids.shape[1]) + 64, 32
    x = torch.full((1, n), ILLADA_MASK_ID, dtype=torch.long, device=dev)
    x[:, :lp] = ids
    x[:, lp:lp + 8] = ids[:, -8:]            # a few non-mask answer tokens
    with torch.no_grad():
        ref = model(x).logits
        enable_dual_cache(model)
        same = model(x).logits
        out_full = model(x, use_cache=True)
        rp = torch.zeros((1, n), dtype=torch.bool, device=dev)
        s, e = lp + 8, lp + 8 + blk
        rp[:, s:e] = True
        blk_logits = model(x[:, s:e], past_key_values=out_full.past_key_values,
                           use_cache=True, replace_position=rp).logits
    a_ok = torch.equal(ref, same)
    say("4a_dual_cache_no_cache_forward", "PASS" if a_ok else "FAIL",
        f"patched forward == iLLaDA forward: {a_ok} (max |diff| "
        f"{(ref.float() - same.float()).abs().max().item():.3g})")
    full_b = out_full.logits[:, s:e].float()
    diff = (full_b - blk_logits.float()).abs().max().item()
    agree = (full_b.argmax(-1) == blk_logits.argmax(-1)).float().mean().item()
    # bf16 kernels round differently for a 32-row and a full-length query, so a near-tie
    # can flip; wrong positions or a wrong cache would put agreement near zero
    say("4b_dual_cache_in_block", "PASS" if agree >= 0.9 else ("WARN" if agree >= 0.5
                                                                  else "FAIL"),
        f"in-block vs full logits: max |diff| {diff:.3g}, argmax agreement {agree:.1%}")

    # 5 Fast-dLLM generation ----------------------------------------------------------------
    from src.fastdllm_split import kv_generate
    k_ok, steps, first = 0, [], None
    for c in cases:
        ids, _ = llada_prepare_input(tok, c["prompt"], dev)
        r = kv_generate(model, "illada", tok, ids, a.tokens, 32, 42, cache="dual",
                        decode="threshold", threshold=0.9, temperature=0.0)
        text = describe(tok, r["generated_ids"])["text"]
        k_ok += bool(gsm8k_score(c, text)["ok"])
        steps.append(r["n_steps"])
        first = first or text
        print(f"  {c['case_id']}: DualCache thr0.9 {r['ms'] / 1e3:.1f} s, {r['n_steps']} steps",
              flush=True)
    say("5_fastdllm_dual_thr0.9", "INFO", f"accuracy {k_ok}/{len(cases)}; steps {steps}; "
        f"first answer: {first[:300]!r}")

    (out / "report.json").write_text(json.dumps(REPORT, indent=2))
    fails = [k for k, v in REPORT.items() if v["status"] == "FAIL"]
    print("\nILLADA SMOKE " + ("PASSED" if not fails else f"FAILED: {fails}"), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
