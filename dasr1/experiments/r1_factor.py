"""R1 result: how much slower the RTX 3060 edge is than the reference A6000, per backend and
split, and the measured link between the 3060 and the cloud machine (for R2's second link).

Both edges ran the same released runtime and PyTorch version on the same questions, in bf16
(run_r1r5.sh, WHO=3060 against the cloud machine over the Internet, WHO=a6000_ref on the cloud
machine itself). The factor is the ratio of edge compute time per denoising step, summed over
the questions both edges answered; it is independent of the network, because edge time is
measured with CUDA events around the edge's own forward pass.

Measured link, two estimates (both reported):
  probe   outputs/link_probe_3060.csv: protocol pings through the tunnel (round trip) and timed
          SSH transfers on the same path (uplink), measured between the runs; used for R2
  answers the 3060's answers minus the reference's on the same question leave the network time;
          with the measured round trip per step the remainder is the uplink transfer

  python experiments/r1_factor.py [--edge 3060] [--ref a6000_ref]
      -> outputs/r1_factor.csv, outputs/r2_settings.env (SLOWDOWN_K4, SLOWDOWN_K20, LINK_MBPS, LINK_RTT_MS)
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PARTS = [("k4", 4), ("k20_fast", 20), ("k20_dllm", 20)]


def load(who, part):
    f = OUT / f"exp26_traces_r1_{who}_{part}" / "runs.csv"
    return pd.read_csv(f) if f.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default="3060")
    ap.add_argument("--ref", default="a6000_ref")
    a = ap.parse_args()
    rows, link = [], []
    for part, split in PARTS:
        e, r = load(a.edge, part), load(a.ref, part)
        if e is None or r is None:
            print(f"missing R1 part {part} ({a.edge}: {e is not None}, {a.ref}: {r is not None})")
            continue
        m = e.merge(r, on=["backend", "case_id", "policy"], suffixes=("_e", "_r"))
        for backend, g in m.groupby("backend"):
            ms_e = g["edge_s_e"].sum() / g["steps_e"].sum() * 1e3
            ms_r = g["edge_s_r"].sum() / g["steps_r"].sum() * 1e3
            per_q = (g["edge_s_e"] / g["steps_e"]) / (g["edge_s_r"] / g["steps_r"])
            rows.append({"backend": backend, "split": split, "questions": len(g),
                         f"edge_ms_per_step_{a.edge}": ms_e, f"edge_ms_per_step_{a.ref}": ms_r,
                         "factor": ms_e / ms_r, "factor_min_question": per_q.min(),
                         "factor_max_question": per_q.max(),
                         f"edge_energy_j_{a.edge}": g["edge_energy_j_e"].mean(),
                         f"edge_energy_above_idle_j_{a.edge}": g["edge_energy_above_idle_j_e"].mean(),
                         f"latency_s_{a.edge}": g["latency_s_e"].mean(),
                         "answers_identical": (g["text_e"] == g["text_r"]).mean(),
                         f"accuracy_{a.edge}": g["ok_e"].mean(), f"accuracy_{a.ref}": g["ok_r"].mean()})
            net = (g["latency_s_e"] - g["edge_s_e"]) - (g["latency_s_r"] - g["edge_s_r"])
            link.append(pd.DataFrame({"bits": g["up_mb_e"] * 8e6,
                                      "transfer_s": net - g["steps_e"] * g["rtt_ms_e"] / 1e3,
                                      "rtt_ms": g["rtt_ms_e"]}))
    if not rows:
        raise SystemExit("no R1 pairs found")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))

    lk = pd.concat(link)
    lk = lk[lk["transfer_s"] > 0]
    ans_mbps = lk["bits"].sum() / lk["transfer_s"].sum() / 1e6 if len(lk) else float("nan")
    ans_rtt = lk["rtt_ms"].median() if len(lk) else float("nan")
    df["link_mbps_from_answers"], df["link_rtt_ms_from_answers"] = ans_mbps, ans_rtt
    print(f"\nlink from the answers: {ans_mbps:.0f} Mbit/s uplink, {ans_rtt:.0f} ms round trip")
    mbps, rtt = ans_mbps, ans_rtt
    pf = OUT / f"link_probe_{a.edge}.csv"
    if pf.is_file():
        p = pd.read_csv(pf)
        p = p[~p["label"].astype(str).str.endswith("_smoke")]
        if len(p) and p["up_mbps"].notna().any():
            mbps = p["up_mbps"].median()
            rtt = p["rtt_median_ms"].median()
            df["link_mbps_probe"], df["link_rtt_ms_probe"] = mbps, rtt
            df["link_down_mbps_probe"] = p["down_mbps"].median()
            print(f"link from the probes ({len(p)} probes): {mbps:.0f} Mbit/s uplink, "
                  f"{p['down_mbps'].median():.0f} Mbit/s downlink, {rtt:.0f} ms round trip (used for R2)")
    df.to_csv(OUT / "r1_factor.csv", index=False)

    def factor(backend, split):
        v = df[(df.backend == backend) & (df.split == split)]["factor"]
        return float(v.iloc[0]) if len(v) else float("nan")

    env = {"SLOWDOWN_K4": factor("fastdllm", 4), "SLOWDOWN_K20": factor("fastdllm", 20),
           "SLOWDOWN_K4_DLLM": factor("dllm_cache", 4), "SLOWDOWN_K20_DLLM": factor("dllm_cache", 20),
           "LINK_MBPS": mbps, "LINK_RTT_MS": rtt}
    (OUT / "r2_settings.env").write_text("".join(f"{k}={v:.2f}\n" for k, v in env.items()))
    print("\nR2 settings:", " ".join(f"{k}={v:.2f}" for k, v in env.items()))
    print(f"-> {OUT / 'r1_factor.csv'}, {OUT / 'r2_settings.env'}")
    bad = [k for k, v in env.items() if not (v == v) or v <= 0]
    if bad:
        raise SystemExit(f"r1_factor: could not compute {bad}")


if __name__ == "__main__":
    main()
