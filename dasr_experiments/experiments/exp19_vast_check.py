"""Check of the Exp19 latency substitution on the clean rented rerun (no GPU).

The lab Exp19 runs shared their cloud GPU with another job, so exp19_clean_latency.py builds
the latency of the plain INT8 / INT4 configurations from their own steps, bytes, edge and
encoding times plus the cloud and sampling time per step of the same computation in bf16
(S3, S4 -> S0; C5, C6 -> C2; K4, K5 -> K2).

The rented rerun (outputs/exp1[13]_*_baselines_vast, 2x RTX A6000, December 2026) measured
the plain-codec configurations and their bf16 references on the same clean GPUs. For every
plain-codec configuration this script evaluates Eq. (latency) at 100 Mbit/s, RTT 20 ms and
edge slowdown 3 in two ways, both from the rented run only:
  * estimated: the substitution of exp19_clean_latency.py (bf16 reference's cloud time);
  * measured:  the configuration's own cloud and sampling time.
The error estimated / measured - 1 shows what the substitution changes. Both values come from
the same machine, so no correction between the lab and rented GPUs is involved.
It also counts the answers of the rented run that equal the lab run's answer (same case).

Run from dasr_experiments/:  python experiments/exp19_vast_check.py
Output: outputs/exp19_vast_check.csv
"""
from pathlib import Path

import pandas as pd

from exp19_clean_latency import SAME_COMPUTE, estimate, latency, own_latency

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RUNS = [  # (model, backend, rented folder, lab folder)
    ("dream", "dllm_cache", "exp11_gsm8k_k4_t256_T0.1_baselines_vast", "exp11_gsm8k_k4_t256_T0.1_baselines"),
    ("llada", "dllm_cache", "exp11_llada_gsm8k_k4_t256_T0_baselines_vast", "exp11_llada_gsm8k_k4_t256_T0_baselines"),
    ("dream", "fastdllm", "exp13_dream_gsm8k_k4_t256_b32_baselines_vast", "exp13_dream_gsm8k_k4_t256_b32_baselines"),
    ("llada", "fastdllm", "exp13_llada_gsm8k_k4_t256_b32_baselines_vast", "exp13_llada_gsm8k_k4_t256_b32_baselines"),
]
MBPS = 100


def main():
    rows = []
    for model, backend, vdir, ldir in RUNS:
        steps = pd.read_csv(OUT / vdir / "steps.csv")
        vruns = pd.read_csv(OUT / vdir / "runs.csv")
        lruns = pd.read_csv(OUT / ldir / "runs.csv")
        for variant, base in SAME_COMPUTE.items():
            own = steps[steps["variant"] == variant]
            if own.empty:
                continue
            est = latency(estimate(own, steps, base).set_index("case_id"), MBPS).mean()
            meas = own_latency(steps, variant, MBPS).mean()
            v = vruns[vruns["variant"] == variant].set_index("case_id")["text"]
            lab = lruns[lruns["variant"] == variant].set_index("case_id")["text"]
            common = v.index.intersection(lab.index)
            same = int((v.loc[common].fillna("") == lab.loc[common].fillna("")).sum())
            rows.append({"model": model, "backend": backend, "variant": variant,
                         "cloud_time_from": base, "n": len(common),
                         f"estimated_{MBPS}mbps_s": est, f"measured_{MBPS}mbps_s": meas,
                         "error": est / meas - 1, "answers_same_as_lab": same})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "exp19_vast_check.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
