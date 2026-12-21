"""Smoke test of the DASR framework (dasr_framework/cloud.py + dasr_framework/edge.py), with checks against
earlier experiments. Started by experiments/run_dasr_smoke.sh, which starts the cloud
server and a slow emulated link first.

  python experiments/dasr_smoke.py --direct 127.0.0.1:7000 --slow 127.0.0.1:7001 [--n 2]
      [--tag TAG] [--cross-gpu]

On two machines (Exp26: the edge on a rented RTX 3060, the cloud on the lab server, see
EXP26_NOTES.md), run it on the edge with --cross-gpu: the single-process references were
computed with an A6000 as the edge, and another GPU computes layers 1..k with slightly
different rounding, so answer identity is then reported as information (count of identical
answers), not as PASS/FAIL.

Checks (first n GSM8K problems):
  selector       temperature 0 -> Fast-dLLM, temperature 0.1 -> dLLM-Cache           PASS/FAIL
  exact_fastdllm Fast-dLLM, bf16 rows: answers identical to Exp16 (single process)    PASS/FAIL
  exact_dllm     dLLM-Cache (official sampler), bf16 rows: identical to Exp16          PASS/FAIL
  plain_codecs   INT8 / INT4 rows: bytes about 1/2 and 1/4 of bf16                    PASS/FAIL
                 answers equal Exp19's single-process plain-codec runs                 (info)
  auto_fast      codec "auto" on the direct link stays bf16                            PASS/FAIL
  auto_slow      codec "auto" on the slow link (10 Mbit/s) switches to INT8            PASS/FAIL
  auto_slow_int4 the same with allow_int4: switches to INT4                           PASS/FAIL
  dllm_adaptive  dLLM-Cache with the default (adaptive) refresh rule runs; answer vs
                 Exp11's single-process adaptive run                                 (info)
  gamma_opt_in   allow_lower_gamma on the slow link lowers gamma at some steps         PASS/FAIL
  concurrent     3 users at once (Fast-dLLM, bf16): same answers as one user          PASS/FAIL
Output: outputs/dasr_smoke[_TAG]/report.json and results.jsonl
"""
import argparse
import copy
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))    # split-dllm/ (dasr_framework)

import pandas as pd  # noqa: E402

from dasr_framework.edge import DASREdge, Request, select_backend  # noqa: E402
from exp10d_gsm8k_refresh import load_cases  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "outputs" / "dasr_smoke"
REF = {  # (file, variant) of single-process runs with the same settings
    "fastdllm_bf16": ("outputs/exp16_fastdllm_dream_gsm8k_k4_t256/runs.csv", "K2_dual_thr0.9", "local"),
    "dllm_bf16": ("outputs/exp16_dllm_cache_dream_gsm8k_k4_t256/runs.csv", "C2_cache_aware", "local"),
    "dllm_adaptive": ("outputs/exp11_gsm8k_k4_t256_T0.1_addon_clean/runs.csv", "A1_adaptive_cache_aware", None),
    "fastdllm_int8": ("outputs/exp13_dream_gsm8k_k4_t256_b32_baselines/runs.csv", "K4_dual_thr0.9_int8abs", None),
    "fastdllm_int4": ("outputs/exp13_dream_gsm8k_k4_t256_b32_baselines/runs.csv", "K5_dual_thr0.9_int4", None),
}


def ref_texts(key):
    path, variant, link = REF[key]
    p = ROOT / path
    if not p.is_file():
        return {}
    d = pd.read_csv(p)
    d = d[d["variant"] == variant]
    if link is not None and "link" in d:
        d = d[d["link"] == link]
    return dict(zip(d["case_id"], d["text"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", required=True)
    ap.add_argument("--slow", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--tag", default="", help="output folder outputs/dasr_smoke_<tag>")
    ap.add_argument("--cross-gpu", action="store_true",
                    help="edge GPU differs from the references' A6000: identity is information")
    a = ap.parse_args()
    global OUT
    if a.tag:
        OUT = ROOT / "outputs" / f"dasr_smoke_{a.tag}"
    OUT.mkdir(parents=True, exist_ok=True)

    def identity(same, ref):
        if not ref:
            return "SKIP (no reference)"
        n = f"{sum(same)}/{len(same)} identical"
        if a.cross_gpu:
            return f"INFO ({n}; edge GPU differs from the references')"
        return "PASS" if all(same) else f"FAIL ({n})"
    cases = load_cases(n=a.n, start=0)
    report, rows = {}, []

    def run(edge, tag, case, **kw):
        r = edge.generate(Request(case["prompt"], case_id=case["case_id"], **kw))
        rows.append({"test": tag, "case_id": case["case_id"], **{k: v for k, v in r.items()}})
        print(f"  {tag:16s} {case['case_id']}: {r['backend']}, {r['latency_s']:.1f} s, {r['steps']} steps, "
              f"{r['up_mb']:.1f} MB, codecs {r['codec_steps']}, gamma-low {r['gamma_low_steps']}", flush=True)
        return r

    report["selector"] = ("PASS" if select_backend(Request("x"), {"fastdllm", "dllm_cache"}) == "fastdllm"
                          and select_backend(Request("x", temperature=0.1), {"fastdllm", "dllm_cache"}) == "dllm_cache"
                          else "FAIL")
    edge = DASREdge(a.direct, split=4)
    print(f"edge connected to {a.direct}, RTT {edge.connect() and edge.rtt_ms:.2f} ms", flush=True)

    # exact tier
    for key, kw in [("fastdllm_bf16", dict(codec="bf16")),
                    ("dllm_bf16", dict(codec="bf16", temperature=0.1, refresh="official"))]:
        ref = ref_texts(key)
        same = [run(edge, key, c, **kw)["text"] == ref.get(c["case_id"]) for c in cases]
        report["exact_fastdllm" if key.startswith("fastdllm") else "exact_dllm"] = identity(same, ref)

    # dLLM-Cache with the framework's default refresh rule (adaptive)
    ref = ref_texts("dllm_adaptive")
    same = [run(edge, "dllm_adaptive", c, codec="bf16", temperature=0.1)["text"] == ref.get(c["case_id"])
            for c in cases[:1]]
    report["dllm_adaptive"] = "INFO (runs; " + identity(same, ref) + ")"

    # plain codecs (Fast-dLLM)
    bf = {r["case_id"]: r for r in rows if r["test"] == "fastdllm_bf16"}
    ok, info = True, []
    for codec in ("int8", "int4"):
        ref = ref_texts(f"fastdllm_{codec}")
        for c in cases:
            r = run(edge, f"fastdllm_{codec}", c, codec=codec)
            b = bf[c["case_id"]]
            share = (r["up_mb"] / r["steps"]) / (b["up_mb"] / b["steps"])   # bytes per step
            want = 0.5 if codec == "int8" else 0.26
            if abs(share - want) > 0.05:
                ok = False
            info.append(f"{codec} {c['case_id']}: bytes per step {share:.3f} of bf16, "
                        f"same as Exp19: {r['text'] == ref.get(c['case_id'])}")
    report["plain_codecs"] = ("PASS" if ok else "FAIL") + " | " + "; ".join(info)
    for c in cases[:1]:
        r = run(edge, "dllm_int8", c, codec="int8", temperature=0.1, refresh="official")
    # link-aware codec choice
    r = run(edge, "auto_fast", cases[0], codec="auto")
    report["auto_fast"] = "PASS" if r["controller"]["codec"] == "bf16" else (
        f"FAIL ({r['controller']}; on a real link this can be correct if the link is slow: "
        f"check throughput_mbps)")
    slow = copy.copy(edge)
    slow.addr, slow.sock = a.slow, None
    print(f"edge connected to {a.slow}, RTT {slow.connect() and slow.rtt_ms:.2f} ms", flush=True)
    r = run(slow, "auto_slow", cases[0], codec="auto")
    report["auto_slow"] = "PASS" if r["controller"]["codec"] == "int8" else f"FAIL ({r['controller']})"
    r4 = run(slow, "auto_slow_int4", cases[0], codec="auto", allow_int4=True)
    report["auto_slow_int4"] = ("PASS" if r4["controller"]["codec"] == "int4"
                                else f"FAIL ({r4['controller']})")
    g = run(slow, "gamma_opt_in", cases[0], codec="auto", allow_lower_gamma=True)
    report["gamma_opt_in"] = ("PASS" if g["gamma_low_steps"] > 0 and g["steps"] <= r["steps"]
                              else f"FAIL (gamma-low steps {g['gamma_low_steps']}, steps {g['steps']} vs {r['steps']})")
    slow.close()

    # concurrent users
    results, errors = {}, []

    def user(u):
        try:
            e = copy.copy(edge)
            e.sock = None
            for c in cases:
                results[(u, c["case_id"])] = e.generate(Request(c["prompt"], codec="bf16"))["text"]
            e.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))
    th = [threading.Thread(target=user, args=(u,)) for u in range(3)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    same = [results.get((u, c["case_id"])) == bf[c["case_id"]]["text"] for u in range(3) for c in cases]
    report["concurrent"] = "PASS" if all(same) and not errors else f"FAIL ({sum(same)}/{len(same)}, {errors[:1]})"
    edge.close()

    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    with (OUT / "results.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print("\nDASR smoke test:")
    for k, v in report.items():
        print(f"  {k:15s} {v}")


if __name__ == "__main__":
    main()
