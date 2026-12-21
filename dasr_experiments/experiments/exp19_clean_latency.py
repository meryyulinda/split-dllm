"""Exp19 latency from clean compute (no GPU).

During the Exp19 runs another job computed on the CLOUD GPU (GPU 1, 03:20-08:32, seen in
gpu_pmon_exp19.log), so the cloud times of the plain-codec baselines are inflated. Their
bytes, steps, edge and encoding times (edge GPU, clean) and their answers are unaffected.
The plain codecs do not change what the cloud computes, only which values it receives,
so for every answer this script takes
  * from the Exp19 run: steps, uplink and downlink bytes, edge and encoding time;
  * from the clean run of the same computation (same case): the cloud and sampling time
    per step, separately for each kind of step (block start / in-block for Fast-dLLM),
    times the Exp19 run's number of steps of that kind;
and evaluates Eq. (latency) as exp11b_network_emulation.latency_s does.
Same computation: S3, S4 -> S0 (static split); C5, C6 -> C2 (dLLM-Cache, cache-aware rows);
K4, K5 -> K2_dual_thr0.9 (Fast-dLLM).
Check: the same method applied to the clean INT8-delta runs (S2, C4, K3, borrowing the cloud
time of S0, C2, K2) is compared with their own measured latency (column check_err).

Run from dasr_experiments/:  python experiments/exp19_clean_latency.py
Output: outputs/exp19_clean_latency.csv (variant, workload, n, acc, up_mb, latency at
        each bandwidth; RTT 20 ms, edge slowdown 3) and the check printed at the end.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RTT_MS, SLOW = 20.0, 3.0
MBPS = [1, 5, 10, 25, 50, 100, 1000]
WORKLOADS = [  # (workload, script, baselines folder, clean folder)
    ("dream_gsm8k", "exp11", "exp11_gsm8k_k4_t256_T0.1_baselines", "exp11_gsm8k_k4_t256_T0.1_addon_clean"),
    ("dream_long", "exp11", "exp11_authored_k4_t128_T0.1_baselines", "exp11_authored_k4_t128_T0.1_addon_clean"),
    ("llada_gsm8k", "exp11", "exp11_llada_gsm8k_k4_t256_T0_baselines", "exp11_llada_gsm8k_k4_t256_T0_clean"),
    ("dream_gsm8k", "exp13", "exp13_dream_gsm8k_k4_t256_b32_baselines", "exp13_dream_gsm8k_k4_t256_b32"),
    ("dream_long", "exp13", "exp13_dream_authored_k4_t128_b32_baselines", "exp13_dream_authored_k4_t128_b32"),
    ("llada_gsm8k", "exp13", "exp13_llada_gsm8k_k4_t256_b32_baselines", "exp13_llada_gsm8k_k4_t256_b32"),
]
SAME_COMPUTE = {"S3_split_int8abs": "S0_split_full", "S4_split_int4": "S0_split_full",
                "C5_cache_aware_int8abs": "C2_cache_aware", "C6_cache_aware_int4": "C2_cache_aware",
                "K4_dual_thr0.9_int8abs": "K2_dual_thr0.9", "K5_dual_thr0.9_int4": "K2_dual_thr0.9"}
CHECK = {"S2_split_int8": "S0_split_full", "C4_cache_aware_int8": "C2_cache_aware",
         "K3_dual_thr0.9_int8": "K2_dual_thr0.9"}


def kind_of(steps):
    return steps["kind"] if "kind" in steps else pd.Series("full", index=steps.index)


def estimate(own, clean, base):
    """Per case: latency terms with the cloud time of `base` (clean) per kind of step."""
    own = own.assign(kind=kind_of(own))
    ref = clean[clean["variant"] == base]
    ref = ref.assign(kind=kind_of(ref), cs=ref["cloud_ms"] + ref["sample_ms"])
    per_step = ref.groupby(["case_id", "kind"])["cs"].mean()
    out = []
    for case, g in own.groupby("case_id"):
        counts = g["kind"].value_counts()
        try:
            cloud = sum(per_step.loc[(case, k)] * n for k, n in counts.items())
        except KeyError:
            continue
        out.append({"case_id": case, "n_steps": len(g), "edge_ms": g["edge_ms"].sum(),
                    "encode_ms": g["encode_ms"].sum(), "up_bytes": g["up_bytes"].sum(),
                    "down_bytes": g["down_bytes"].sum(), "cloud_sample_ms": cloud})
    return pd.DataFrame(out)


def latency(t, mbps):
    bytes_per_ms = mbps * 1e6 / 8 / 1000
    return (SLOW * (t["edge_ms"] + t["encode_ms"]) + (t["up_bytes"] + t["down_bytes"]) / bytes_per_ms
            + t["n_steps"] * RTT_MS + t["cloud_sample_ms"]) / 1000


def own_latency(steps, variant, mbps):
    g = steps[steps["variant"] == variant]
    t = g.groupby("case_id").agg(n_steps=("step", "size"), edge_ms=("edge_ms", "sum"),
                                 encode_ms=("encode_ms", "sum"), up_bytes=("up_bytes", "sum"),
                                 down_bytes=("down_bytes", "sum"), cloud_ms=("cloud_ms", "sum"),
                                 sample_ms=("sample_ms", "sum"))
    t["cloud_sample_ms"] = t["cloud_ms"] + t["sample_ms"]
    return latency(t, mbps)


def main():
    rows, checks = [], []
    for workload, script, bdir, cdir in WORKLOADS:
        b_steps = pd.read_csv(OUT / bdir / "steps.csv")
        c_steps = pd.read_csv(OUT / cdir / "steps.csv")
        acc = pd.read_csv(OUT / bdir / "summary_by_variant.csv").set_index("variant")["acc"]
        for variant, base in SAME_COMPUTE.items():
            own = b_steps[b_steps["variant"] == variant]
            if own.empty:
                continue
            t = estimate(own, c_steps, base)
            row = {"workload": workload, "backend": "dllm_cache" if script == "exp11" else "fastdllm",
                   "variant": variant, "cloud_time_from": f"{cdir}:{base}", "n": len(t),
                   "acc": float(acc.get(variant, float("nan"))),
                   "up_mb": t["up_bytes"].mean() / 1e6, "steps": t["n_steps"].mean()}
            row.update({f"latency_{m}mbps_s": latency(t, m).mean() for m in MBPS})
            rows.append(row)
        for variant, base in CHECK.items():
            own = c_steps[c_steps["variant"] == variant]
            if own.empty:
                continue
            est = latency(estimate(own, c_steps, base).set_index("case_id"), 100).mean()
            meas = own_latency(c_steps, variant, 100).mean()
            checks.append({"workload": workload, "variant": variant, "estimated_100mbps_s": est,
                           "own_100mbps_s": meas, "check_err": est / meas - 1})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "exp19_clean_latency.csv", index=False)
    pd.set_option("display.width", 220)
    print(out[["workload", "backend", "variant", "n", "acc", "up_mb", "steps", "latency_10mbps_s",
               "latency_100mbps_s"]].round(3).to_string(index=False))
    print("\ncheck (method applied to clean INT8-delta runs, 100 Mbit/s):")
    print(pd.DataFrame(checks).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
