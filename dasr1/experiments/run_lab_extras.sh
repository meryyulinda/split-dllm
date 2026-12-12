#!/usr/bin/env bash
# Lab extras (December 2026), accuracy and drift only, so a shared GPU is fine (no timing):
#   1. Table 3, HumanEval (164 problems): Fast-dLLM at gamma = 0.8, and dLLM-Cache with its
#      demonstration schedule (Kp = 100, Kr = 7). Each runs with its own reference again (one
#      token per step / no cache), so lost and gained are counted in the same folder:
#        outputs/exp20_breadth_fastdllm_dream_humaneval_t3b/, outputs/exp20_breadth_dllm_cache_dream_humaneval_t3b/
#   2. RQ1: Dream's layer-by-layer hidden-state drift on 5 GSM8K problems with 256 steps:
#        outputs/exp2b_drift_gsm8k/
# Needs about 17 GB free on the chosen GPU (bash ~/gpu_status.sh 17). From dasr1/:
#   SMOKE=1 GPU=2 bash experiments/run_lab_extras.sh > lab_extras_smoke.log 2>&1     # ~10 min
#   GPU=2 nohup bash experiments/run_lab_extras.sh > lab_extras.log 2>&1 &            # ~2-2.5 h
# Re-running resumes (finished problems are kept). Ends with "LAB EXTRAS DONE" or "LAB EXTRAS FAILED".
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export HF_HUB_OFFLINE=1
SFX=""; NHE="None"; NDRIFT=5; STEPS=256
[ "${SMOKE:-0}" = "1" ] && { SFX="_smoke"; NHE=2; NDRIFT=1; STEPS=32; }
fail=0
log() { echo "$(date '+%F %T') $*"; }
py() {  # $1 = label, $2 = config overrides for exp20_breadth.py
  log "=== $1"
  python - "$2" <<'PY'
import runpy, sys
import configs.experiment_config as c
exec(sys.argv[1], vars(c))
sys.argv = ["experiments/exp20_breadth.py"]
runpy.run_path("experiments/exp20_breadth.py", run_name="__main__")
PY
  local rc=$?
  log "$1 exited with $rc"; [ $rc = 0 ] || fail=1
}
log "GPU $CUDA_VISIBLE_DEVICES: $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.free --format=csv,noheader)"
COMMON="
EXP20_TASKS = ['humaneval']
EXP20_N_HUMANEVAL = $NHE
EXP20_DEVICE = 'cuda:0'
EXP20_MODEL = 'dream'
EXP20_OUTPUT_TAG = '_humaneval_t3b$SFX'
"
py "HumanEval, Fast-dLLM gamma 0.8" "$COMMON
EXP20_BACKEND = 'fastdllm'
EXP20_CONFIG_NAMES = ['one_token_per_step', 'fastdllm_gamma0.8']"
py "HumanEval, dLLM-Cache demonstration schedule" "$COMMON
EXP20_BACKEND = 'dllm_cache'
EXP20_CONFIG_NAMES = ['uncached', 'dllm_cache_demo']"
log "=== Dream drift, GSM8K, $STEPS steps"
python experiments/exp2b_drift_gsm8k.py --n "$NDRIFT" --steps "$STEPS" --tag "$SFX"
rc=$?; log "drift exited with $rc"; [ $rc = 0 ] || fail=1
# the same reference twice must give the same answers as the earlier runs (determinism check)
python - "$SFX" <<'PY'
import sys
from pathlib import Path
import pandas as pd
sfx = sys.argv[1]
for backend, ref in (("fastdllm", "one_token_per_step"), ("dllm_cache", "uncached")):
    new = Path(f"outputs/exp20_breadth_{backend}_dream_humaneval_t3b{sfx}/runs.csv")
    old = Path(f"outputs/exp20_breadth_{backend}_dream_humaneval/runs.csv")
    if not (new.is_file() and old.is_file()):
        print(f"{backend}: reference check skipped (missing {new if not new.is_file() else old})")
        continue
    a, b = pd.read_csv(new), pd.read_csv(old)
    a, b = a[a.config == ref], b[b.config == ref]
    m = a.merge(b, on=["task", "seed", "case_id"], suffixes=("_new", "_old"))
    same = (m["text_new"] == m["text_old"]).sum()
    print(f"{backend}: reference reproduced on {same} of {len(m)} problems "
          f"(accuracy {a['ok'].mean():.3f} now, {b['ok'].mean():.3f} before)")
PY
[ $fail = 0 ] && log "LAB EXTRAS DONE" || log "LAB EXTRAS FAILED (see above; re-run to resume)"
