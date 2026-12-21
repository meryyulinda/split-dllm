"""Exp23 tables (no GPU): the HotpotQA rows of the main table and of the Fast-dLLM table.

Run from dasr_experiments/ after run_exp23.sh:  python experiments/exp23_tables.py

Main table (dLLM-Cache backend): computed exactly as experiments/exp11c_tables_figures.py
computes the other workloads' rows (analytic FLOPs, emulated latency at 100 Mbit/s, 20 ms,
edge 3x slower, energy of both GPUs), from outputs/exp11_hotpotqa_k4_t128_T0.1, plus the
cloud GPU time per answer (cloud layers + sampler; all layers for cloud-only rows) and the
plain INT8 / INT4 rows (S3, S4, C5, C6; clean in this session).
Fast-dLLM table: from outputs/exp13_dream_hotpotqa_k4_t128_b32 (summary_by_variant.csv,
emulated_summary.csv at 100 Mbit/s, 20 ms, edge 3x slower).

Outputs: outputs/exp23_tables/main_rows.csv, outputs/exp23_tables/fastdllm_rows.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp11c_tables_figures as c11  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "outputs" / "exp23_tables"
LABEL, FOLDER, TOKENS = "HotpotQA", "exp11_hotpotqa_k4_t128_T0.1", 128
FAST = ROOT / "outputs" / "exp13_dream_hotpotqa_k4_t128_b32"
PLAIN = {"S3_split_int8abs": "Static split (plain INT8)", "S4_split_int4": "Static split (plain INT4)",
         "C5_cache_aware_int8abs": "DASR + dLLM-Cache (plain INT8)",
         "C6_cache_aware_int4": "DASR + dLLM-Cache (plain INT4)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c11.WORKLOADS = {LABEL: (FOLDER, TOKENS, "dream")}
    runs, steps, flops = c11.load_workload(LABEL, FOLDER, TOKENS, "dream")
    _, em = c11.emu.emulate(steps, runs)
    main_t, _ = c11.build_tables(runs, flops, {LABEL: em}, {LABEL: TOKENS})
    summ = pd.read_csv(ROOT / "outputs" / FOLDER / "summary_by_variant.csv").set_index("variant")
    cloud_s = (summ["mean_cloud_ms"] + summ["mean_sample_ms"]) / 1000
    all_s = (summ["mean_edge_ms"] + summ["mean_cloud_ms"] + summ["mean_sample_ms"]) / 1000
    main_t["cloud_gpu_s"] = [all_s.get("S0_split_full") if v == "cloud_only"
                             else all_s.get("C1_cache_full") if v == "cloud_only_cache"
                             else cloud_s.get(v) for v in main_t["variant"]]
    ref = em[(em.bandwidth_mbps == 100) & (em.rtt_ms == 20) & (em.edge_slowdown == 3.0)].set_index("variant")
    fl = flops.groupby("variant").mean(numeric_only=True)
    en = runs.groupby("variant")[["edge_energy_j", "cloud_energy_j"]].mean().sum(axis=1)
    acc = runs.groupby("variant")["ok"].mean()
    up = runs.groupby("variant")["up_mb"].mean()
    extra = [{"workload": LABEL, "method": name, "variant": v, "accuracy": acc[v],
              "edge_tflops": fl.loc[v, "edge_tflops"], "cloud_tflops": fl.loc[v, "cloud_tflops"],
              "uplink_mb": up[v], "latency_s": ref.loc[v, "mean_latency_s"], "energy_j": en[v],
              "cloud_gpu_s": cloud_s[v]} for v, name in PLAIN.items() if v in ref.index]
    main_t = pd.concat([main_t, pd.DataFrame(extra)], ignore_index=True)
    regress = summ["regressions"].to_dict()
    main_t["regressions_vs_S0"] = main_t["variant"].map(regress)
    main_t.to_csv(OUT / "main_rows.csv", index=False)

    s = pd.read_csv(FAST / "summary_by_variant.csv").set_index("variant")
    e = pd.read_csv(FAST / "emulated_summary.csv")
    e = e[(e.bandwidth_mbps == 100) & (e.rtt_ms == 20) & (e.edge_slowdown == 3.0)].set_index("variant")
    rows = [{"variant": v, "steps": s.loc[v, "mean_steps"], "up_mb": s.loc[v, "mean_up_mb"],
             "latency_s": e.loc[v, "mean_latency_s"], "acc": s.loc[v, "acc"],
             "lost": s.loc[v, "regressions"], "gained": s.loc[v, "improvements"],
             "mcnemar_p": s.loc[v, "mcnemar_p"]} for v in s.index if v in e.index]
    co = "cloud_only:K2_dual_thr0.9"
    if co in e.index:
        rows.append({"variant": "cloud_only_fastdllm", "steps": s.loc["K2_dual_thr0.9", "mean_steps"],
                     "up_mb": 0.0, "latency_s": e.loc[co, "mean_latency_s"],
                     "acc": s.loc["K2_dual_thr0.9", "acc"]})
    fast = pd.DataFrame(rows)
    fast.to_csv(OUT / "fastdllm_rows.csv", index=False)
    pd.set_option("display.width", 220)
    print(main_t[["method", "variant", "accuracy", "edge_tflops", "cloud_tflops", "cloud_gpu_s",
                  "uplink_mb", "latency_s", "energy_j", "regressions_vs_S0"]].round(2).to_string(index=False))
    print()
    print(fast.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
