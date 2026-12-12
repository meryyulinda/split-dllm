"""Exp2b (December 2026): layer-by-layer hidden-state drift on GSM8K with 256 steps.

Exp2 measured the drift on one short prompt (64 tokens in 64 steps). This repeats it with the
decoding of the rest of the paper: Dream-v0-Instruct-7B, the first N GSM8K test problems with
the zero-shot chat prompt, 256 tokens in 256 steps, entropy sampler, temperature 0.1, top-p 0.9,
seed 42 for every problem. Hooks on layers 4, 8, ..., 28 compare every hidden row of the answer
with the same row at the previous denoising step (src/hidden_state_tracker.py, as Exp2), and
the token history gives how many tokens each step committed.

Accuracy-only conditions: no timing is measured, so a shared GPU is fine.
  CUDA_VISIBLE_DEVICES=0 python experiments/exp2b_drift_gsm8k.py [--n 5] [--tag _smoke --n 1 --steps 32]

Output: outputs/exp2b_drift_gsm8k<tag>/
  hidden_drift.csv   one row per problem, layer and transition (mean/median/max/min drift and
                     the share of active rows at thresholds 1e-4 ... 1e-2), plus the tokens
                     committed by the step before that transition
  commits.csv        tokens committed per step and problem
  summary.csv        per layer: mean drift and mean active-row ratios over problems and transitions
  answers.csv        the generated answers
  metadata.json      settings, versions, GPU
A restarted run keeps the problems already finished.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

from configs.experiment_config import DRIFT_EPSILON, MODEL_NAME, SELECTED_LAYERS  # noqa: E402
from exp10d_gsm8k_refresh import load_cases  # noqa: E402
from src.generation import prepare_prompt  # noqa: E402
from src.hidden_state_tracker import HiddenDriftTracker  # noqa: E402
from src.model_loader import load_dream_model  # noqa: E402
from src.utils import set_seed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def commits_per_step(history, start, mask_id, initial):
    """Tokens committed by each step's update (1-based step -> count), answer region only."""
    prev = initial[start:]
    out = {}
    for s, h in enumerate(history, start=1):
        cur = h[0, start:] if h.dim() == 2 else h[start:]
        out[s] = int(((prev == mask_id) & (cur != mask_id)).sum().item())
        prev = cur
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="first N GSM8K test problems")
    ap.add_argument("--steps", type=int, default=256, help="denoising steps = new tokens")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = ROOT / "outputs" / f"exp2b_drift_gsm8k{a.tag}"
    out.mkdir(parents=True, exist_ok=True)

    model, tok = load_dream_model(MODEL_NAME)
    mask_id = int(tok.mask_token_id)
    cases = load_cases(n=a.n, start=0)
    records, commits, answers = [], [], []
    if (out / "answers.csv").is_file():          # resume after a stop
        answers = pd.read_csv(out / "answers.csv").to_dict("records")
        done = {a_["case_id"] for a_ in answers}
        records = [r for r in pd.read_csv(out / "hidden_drift.csv").to_dict("records") if r["case_id"] in done]
        commits = [r for r in pd.read_csv(out / "commits.csv").to_dict("records") if r["case_id"] in done]
        print(f"resume: {len(done)} problems kept", flush=True)
    t_start = time.time()
    for case in cases:
        if any(a_["case_id"] == case["case_id"] for a_ in answers):
            continue
        set_seed(a.seed)
        inputs = prepare_prompt(tok, case["prompt"])
        n_prompt = inputs["input_ids"].shape[1]
        tracker = HiddenDriftTracker(selected_layers=SELECTED_LAYERS, prompt_length=n_prompt,
                                     eps=DRIFT_EPSILON)
        tracker.register(model)
        try:
            with torch.no_grad():
                res = model.diffusion_generate(
                    inputs=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                    max_new_tokens=a.steps, steps=a.steps, temperature=0.1, top_p=0.9, top_k=None,
                    alg="entropy", output_history=True, return_dict_in_generate=True)
                seq = res.sequences
                # one extra forward on the final state, as Exp2: T forwards -> T transitions
                _ = model(input_ids=seq, attention_mask=torch.ones(seq.shape, dtype=torch.bool,
                                                                   device=seq.device))
        finally:
            tracker.remove()
        initial = torch.cat([inputs["input_ids"][0],
                             torch.full((a.steps,), mask_id, device=seq.device)])
        cps = commits_per_step(res.history or [], n_prompt, mask_id, initial)
        for r in tracker.records:
            r.update(case_id=case["case_id"], committed_before=cps.get(int(r["transition"])))
        records += tracker.records
        commits += [{"case_id": case["case_id"], "step": s, "committed": c} for s, c in cps.items()]
        text = tok.decode(seq[0, n_prompt:], skip_special_tokens=True)
        answers.append({"case_id": case["case_id"], "prompt_tokens": n_prompt, "text": text})
        steps_one = sum(1 for c in cps.values() if c == 1)
        print(f"{case['case_id']}: prompt {n_prompt} tokens, {len(cps)} steps, "
              f"{steps_one} commit exactly one token, {sum(1 for c in cps.values() if c == 0)} commit none",
              flush=True)
        pd.DataFrame(records).to_csv(out / "hidden_drift.csv", index=False)
        pd.DataFrame(commits).to_csv(out / "commits.csv", index=False)
        pd.DataFrame(answers).to_csv(out / "answers.csv", index=False)

    df = pd.DataFrame(records)
    act = [c for c in df.columns if c.startswith("active_ratio_")]
    summary = df.groupby("layer").agg(mean_drift=("mean_drift", "mean"),
                                      median_drift=("median_drift", "median"),
                                      **{c: (c, "mean") for c in act}).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "experiment": "Exp2b: layer-by-layer hidden-state drift, GSM8K, 256 steps",
        "model": MODEL_NAME, "problems": [c["case_id"] for c in cases], "steps": a.steps,
        "new_tokens": a.steps, "sampler": "entropy", "temperature": 0.1, "top_p": 0.9,
        "seed": a.seed, "layers": SELECTED_LAYERS, "drift_eps": DRIFT_EPSILON,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
        "seconds_this_run": round(time.time() - t_start, 1),
    }, indent=2))
    pd.set_option("display.width", 200)
    print("\nper layer (means over problems and transitions):")
    print(summary.round(4).to_string(index=False))
    print(f"\nExp2b done. Output: {out}")


if __name__ == "__main__":
    main()
