"""R1 result: how much slower the RTX 3060 edge is than the lab's A6000, per backend and split,
and the measured link between the 3060 and the lab (for R2's second link).

Both edges ran the same released runtime and PyTorch version on the same questions, in bf16
against the same lab cloud (run_r1r5.sh, WHO=3060 and WHO=lab_a6000). The factor is the ratio
of edge compute time per denoising step, summed over the questions both edges answered.

Measured link: the 3060's answers minus the lab reference's on the same question leave the
network time (edge compute removed); with the measured round trip per step, the remainder is
the uplink transfer, so throughput = uplink bits / (network time - steps x RTT), pooled.

  python experiments/r1_factor.py          -> outputs/r1_factor.csv (+ printed R2 settings)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PARTS = [("k4", 4), ("k20_fast", 20), ("k20_dllm", 20)]


def load(who, part):
    f = OUT / f"exp26_traces_r1_{who}_{part}" / "runs.csv"
    return pd.read_csv(f) if f.is_file() else None


def main():
    rows, link = [], []
    for part, split in PARTS:
        a, b = load("3060", part), load("lab_a6000", part)
        if a is None or b is None:
            print(f"missing R1 part {part} (3060: {a is not None}, lab: {b is not None})")
            continue
        m = a.merge(b, on=["backend", "case_id", "policy"], suffixes=("_3060", "_lab"))
        for backend, g in m.groupby("backend"):
            ms3060 = g["edge_s_3060"].sum() / g["steps_3060"].sum() * 1e3
            mslab = g["edge_s_lab"].sum() / g["steps_lab"].sum() * 1e3
            same = (g["text_3060"] == g["text_lab"]).mean()
            rows.append({"backend": backend, "split": split, "questions": len(g),
                         "edge_ms_per_step_3060": ms3060, "edge_ms_per_step_lab_a6000": mslab,
                         "factor": ms3060 / mslab,
                         "edge_energy_j_3060": g["edge_energy_j_3060"].mean(),
                         "edge_energy_j_lab_a6000": g["edge_energy_j_lab"].mean(),
                         "answers_identical": same})
            net = (g["latency_s_3060"] - g["edge_s_3060"]) - (g["latency_s_lab"] - g["edge_s_lab"])
            rtt = g["rtt_ms_3060"] / 1e3
            link.append(pd.DataFrame({"bits": g["up_mb_3060"] * 8e6,
                                      "transfer_s": net - g["steps_3060"] * rtt,
                                      "rtt_ms": g["rtt_ms_3060"]}))
    if not rows:
        return
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    if link:
        lk = pd.concat(link)
        lk = lk[lk["transfer_s"] > 0]
        mbps = lk["bits"].sum() / lk["transfer_s"].sum() / 1e6
        rtt = lk["rtt_ms"].median()
        df["link_mbps"], df["link_rtt_ms"] = mbps, rtt
        print(f"\nmeasured 3060-lab link: {mbps:.0f} Mbit/s uplink, {rtt:.0f} ms round trip")
        f4 = df[(df.backend == "fastdllm") & (df.split == 4)]["factor"]
        f20 = df[(df.backend == "fastdllm") & (df.split == 20)]["factor"]
        if len(f4) and len(f20):
            print("R2 settings (Fast-dLLM):  LINKS=\"paper:100:20 measured:%.0f:%.0f\"  "
                  "SLOWDOWN split4 = %.2f, split20 = %.2f" % (mbps, rtt, f4.iloc[0], f20.iloc[0]))
    df.to_csv(OUT / "r1_factor.csv", index=False)
    print(f"-> {OUT / 'r1_factor.csv'}")


if __name__ == "__main__":
    main()
