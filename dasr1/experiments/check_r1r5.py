"""Completeness and plausibility check of R1 / R5 results, used by run_r1r5.sh on the machine
that ran them and by the lab watcher on its copy (so "finished" means the copied data is whole).

  python experiments/check_r1r5.py --who 3060 [--parts "r1 r5"] [--smoke] [--guarded]
                                   [--root outputs]  [--traces step_100_10,phone_lte_lab,tmobile_lte_up]

Per result folder: the expected number of answers, no missing timing / energy / link column,
edge power between 3 W and the GPU's power limit (read from NVML on the machine itself, or from
outputs/edge_power_limit_<who>.txt written by run_r1r5.sh when checked elsewhere), energy above
idle not negative, and every answer guarded when --guarded. Exit code 0 only if all pass.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

FULL_TRACES = "step_100_10,phone_lte_lab,tmobile_lte_up"


def power_limit(root, who):
    f = Path(root) / f"edge_power_limit_{who}.txt"
    if f.is_file():
        return float(f.read_text().split()[0])
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0] or 0)
        return pynvml.nvmlDeviceGetEnforcedPowerLimit(pynvml.nvmlDeviceGetHandleByIndex(gpu)) / 1e3
    except Exception:  # noqa: BLE001 - no GPU here and no file: skip the power check
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", required=True)
    ap.add_argument("--parts", default="r1 r5")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--guarded", action="store_true")
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--traces", default=None)
    a = ap.parse_args()
    n, sfx = (1, "_smoke") if a.smoke else (10, "")
    traces = (a.traces or ("step_100_10" if a.smoke else FULL_TRACES)).split(",")
    parts = a.parts.split()
    want = {}
    if "r1" in parts:
        want[f"r1_{a.who}_k4{sfx}"] = 2 * n
        want[f"r1_{a.who}_k20_fast{sfx}"] = n
        want[f"r1_{a.who}_k20_dllm{sfx}"] = n
    if "r5" in parts:
        want[f"r5_{a.who}{sfx}"] = len(traces) * n * (6 + 5)
    limit_w = power_limit(a.root, a.who)
    bad = 0
    for tag, rows in want.items():
        f = Path(a.root) / f"exp26_traces_{tag}" / "runs.csv"
        if not f.is_file():
            print(f"FAIL {tag}: no runs.csv")
            bad += 1
            continue
        r = pd.read_csv(f)
        problems = []
        if len(r) != rows:
            problems.append(f"{len(r)}/{rows} answers")
        if len(r.drop_duplicates(["backend", "trace", "case_id", "policy"])) != len(r):
            problems.append("duplicate answers")
        for c in ("edge_s", "cloud_s", "edge_energy_j", "edge_energy_above_idle_j", "edge_idle_w",
                  "latency_s", "wall_s", "steps", "up_mb", "rtt_ms", "text"):
            if c not in r or r[c].isna().any():
                problems.append(f"{c} missing")
        if {"edge_energy_j", "wall_s"} <= set(r.columns) and len(r):
            w = r["edge_energy_j"] / r["wall_s"]
            hi = (limit_w or 1e9) * 1.05
            if (w > hi).any() or (w < 3).any():
                problems.append(f"edge power {w.min():.0f}-{w.max():.0f} W outside 3-{limit_w or '?'} W")
        if "edge_energy_above_idle_j" in r and (r["edge_energy_above_idle_j"] < 0).any():
            problems.append("energy above idle negative (idle power measured wrong)")
        if a.guarded and ("guarded" not in r or not r["guarded"].astype(str).str.lower().eq("true").all()):
            problems.append("not every answer guarded")
        bf = r[r["policy"] == "bf16"] if "policy" in r else r.iloc[0:0]
        per_step = (bf.groupby("backend")["edge_s"].sum() / bf.groupby("backend")["steps"].sum() * 1e3).round(2)
        bad += bool(problems)
        idle = r["edge_idle_w"].iloc[0] if "edge_idle_w" in r and len(r) else float("nan")
        print(f"{'OK  ' if not problems else 'FAIL'} {tag}: {len(r)} answers, accuracy "
              f"{r['ok'].mean() if len(r) else float('nan'):.2f}, edge ms/step (bf16) {per_step.to_dict()}, "
              f"energy J/answer {r['edge_energy_j'].mean() if len(r) else float('nan'):.0f} "
              f"(above idle {r['edge_energy_above_idle_j'].mean() if len(r) else float('nan'):.0f}, idle {idle:.1f} W)"
              + (f" | {'; '.join(problems)}" if problems else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
