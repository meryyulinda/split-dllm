"""Exp20 summary (no GPU): accuracy and answers lost / gained on ONE seed, with the exact
McNemar test against each backend's reference.

Why one seed: Dream at T=0.1 / top-p 0.9 gave word-for-word identical answers with seeds
42, 43 and 44 (checked below), so pooling the three seeds counts every answer three times
and makes McNemar's p far too small. This replaces summary.csv's pooled test.

Run from dasr_experiments/:  python experiments/exp20_summary.py
Output: outputs/exp20_summary.csv (one row per backend, task, configuration),
        outputs/exp20_seed_identity.csv (share of answers identical across seeds)
"""
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
REFERENCE = {"dllm_cache": "uncached", "fastdllm": "one_token_per_step"}


def mcnemar(lost, gained):
    n = lost + gained
    if n == 0:
        return 1.0
    k = min(lost, gained)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    rows, ident = [], []
    for backend, ref in REFERENCE.items():
        for task in ("gsm8k", "humaneval"):
            path = ROOT / "outputs" / f"exp20_breadth_{backend}_dream_{task}" / "runs.csv"
            if not path.is_file():
                print(f"missing {path}", file=sys.stderr)
                continue
            d = pd.read_csv(path)
            if d["seed"].nunique() > 1:
                p = d.pivot_table(index=["config", "case_id"], columns="seed", values="text",
                                  aggfunc="first")
                for cfg, share in (p.nunique(axis=1) == 1).groupby(level=0).mean().items():
                    ident.append({"backend": backend, "task": task, "config": cfg,
                                  "seeds": ",".join(map(str, sorted(d["seed"].unique()))),
                                  "identical_across_seeds": share})
            s = d[d["seed"] == SEED]
            r = s[s["config"] == ref].set_index("case_id")["ok"].astype(bool)
            for cfg, g in s.groupby("config", sort=False):
                x = g.set_index("case_id")["ok"].astype(bool).reindex(r.index)
                lost, gained = int((r & ~x).sum()), int((~r & x).sum())
                rows.append({"backend": backend, "task": task, "config": cfg,
                             "paper_name": g["paper_name"].iloc[0], "seed": SEED, "n": len(r),
                             "acc": x.mean(), "lost": lost, "gained": gained,
                             "mcnemar_p": mcnemar(lost, gained), "mean_steps": g["n_steps"].mean(),
                             "identical_to_reference": g["same_as_ref"].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs" / "exp20_summary.csv", index=False)
    pd.DataFrame(ident).to_csv(ROOT / "outputs" / "exp20_seed_identity.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns=["paper_name"]).round(3).to_string(index=False))
    if ident:
        print(pd.DataFrame(ident).to_string(index=False))


if __name__ == "__main__":
    main()
