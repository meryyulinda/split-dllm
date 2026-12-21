"""Exp10E: the prompt-tail check of Exp10B on HotpotQA instead of the 12 authored cases.

Run from dasr_experiments/ (one GPU, about 20 GB):  python experiments/exp10e_prompt_tail_hotpotqa.py
(or nohup bash experiments/run_exp10e.sh > exp10e.log 2>&1 &)

Question (RQ3, Section "Prompt-tail correction"): with the official Dream adapter of
dLLM-Cache, the first answer position is predicted from the last prompt row, which the
adapter keeps in the prompt cache; with a long prompt-refresh interval the first word of
the answer is then decided from stale features. The correction (prompt_tail_rows=1)
moves that row to the answer set. Exp10B tested this on 12 authored prompts; Exp10E
repeats it on the first 30 HotpotQA questions of the prototype (about 1,530-token
prompts), where the prompt is long and the effect should be strongest.

Setting: the demonstration schedule of the official Dream demo (Kp=100, Kr=7, rho=0.25),
128 tokens in 128 steps (as the HotpotQA prototype runs), Dream's paper setting for the
samplers (temperature 0.1, top-p 0.9, seed 42), both remasking orders:
  A0_origin_official / A1_origin_tailfix    (alg="origin", random order)
  B0_entropy_official / B1_entropy_tailfix  (alg="entropy", the paper's default)
Every cached run is compared with the uncached run of the same sampler and seed
(baselines.csv). The numbers for the paper: answers identical to the uncached ones
(exact_final in runs.csv / summary_by_variant.csv), first token equal, accuracy.

Output: outputs/exp10e_hotpotqa_T0.1/ (same files as Exp10B; see exp10_common.run_grid).
SMOKE=1 runs the first 2 questions only, into outputs/exp10e_hotpotqa_T0.1_smoke/, so the
full run starts from scratch in its own folder.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp10_common import ROOT, cfg, run_grid  # noqa: E402  (sets sys.path for dasr_experiments/)

from src.hotpotqa import hotpot_score, load_hotpotqa  # noqa: E402

DEMO = ("fixed", 100, 7, 0.25)  # official demo_Dream.py setting, as in Exp10A/10B
VARIANTS = [
    {"name": "A0_origin_official", "alg": "origin", "prompt_tail_rows": 0, "policy": DEMO},
    {"name": "A1_origin_tailfix", "alg": "origin", "prompt_tail_rows": 1, "policy": DEMO},
    {"name": "B0_entropy_official", "alg": "entropy", "prompt_tail_rows": 0, "policy": DEMO},
    {"name": "B1_entropy_tailfix", "alg": "entropy", "prompt_tail_rows": 1, "policy": DEMO},
]
DATA = ROOT / "data" / "hotpotqa" / "dev_distractor_first100.jsonl"   # prepared by run_exp23.sh
SMOKE = os.environ.get("SMOKE", "0") == "1"
N = 2 if SMOKE else int(getattr(cfg, "EXP10E_N", 30))
TEMPERATURE = float(getattr(cfg, "EXP10E_TEMPERATURE", 0.1))
TOP_P = getattr(cfg, "EXP10E_TOP_P", 0.9)
SEEDS = [int(x) for x in getattr(cfg, "EXP10E_SEEDS", [42])]


def main():
    run_grid(
        experiment="Exp10E prompt-tail correction on HotpotQA" + (" (smoke)" if SMOKE else ""),
        variants=VARIANTS,
        out_dir=ROOT / "outputs" / f"exp10e_hotpotqa_T{TEMPERATURE:g}{'_smoke' if SMOKE else ''}",
        seeds=SEEDS,
        new_tokens=int(getattr(cfg, "EXP10E_NEW_TOKENS", 128)),
        steps=int(getattr(cfg, "EXP10E_STEPS", 128)),
        temperature=TEMPERATURE,
        top_p=TOP_P if TEMPERATURE > 0 else None,
        cases=load_hotpotqa(DATA, n=N),
        score_fn=hotpot_score,
        warmup_runs=1,
        run_timing=False,
        resume=True,
    )


if __name__ == "__main__":
    main()
