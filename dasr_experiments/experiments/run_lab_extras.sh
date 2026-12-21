#!/usr/bin/env bash
# Lab extras (December 2026). They measure answers only (no timing), so other jobs computing on
# the same GPU do not change the results; what they need is free GPU memory.
#   1. Table 3, HumanEval (164 problems): Fast-dLLM at gamma = 0.8, and dLLM-Cache with its
#      demonstration schedule (Kp = 100, Kr = 7), each with its own reference again (one token
#      per step / no cache) in the same folder, so lost and gained are counted there:
#        outputs/exp20_breadth_fastdllm_dream_humaneval_t3b/, outputs/exp20_breadth_dllm_cache_dream_humaneval_t3b/
#   2. RQ1: Dream's layer-by-layer hidden-state drift on 5 GSM8K problems with 256 steps:
#        outputs/exp2b_drift_gsm8k/
#   3. with L1=1: L1, the released runtime against the prototype on 10 GSM8K problems
#      (run_dasr_smoke.sh; its references were made on these lab A6000s): outputs/dasr_smoke_n10/
# Before every step it waits until a GPU has enough free memory (17 GB; 28 GB for L1), checking
# every 5 min, and takes the GPU with the most free memory (GPU=auto) or the GPU you name.
# A step that fails (out of memory because another job grew, or killed) is retried after 2 min,
# up to RETRIES times, continuing from the problems already finished. If the whole script is
# stopped, run the same command again: it continues where it stopped.
# From dasr_experiments/:
#   SMOKE=1 bash experiments/run_lab_extras.sh > lab_extras_smoke.log 2>&1          # ~15 min
#   L1=1 nohup bash experiments/run_lab_extras.sh > lab_extras.log 2>&1 &            # ~3 h + waiting
#   GPU=2 ...   use GPU 2 only (default: auto)
# Ends with "LAB EXTRAS DONE" or "LAB EXTRAS FAILED".
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
GPU_CHOICE="${GPU:-auto}"; RETRIES="${RETRIES:-20}"; WAIT_S="${WAIT_S:-300}"; RETRY_S="${RETRY_S:-120}"; L1="${L1:-0}"
SFX=""; NHE="None"; NDRIFT=5; STEPS=256; NL1=10
[ "${SMOKE:-0}" = "1" ] && { SFX="_smoke"; NHE=2; NDRIFT=1; STEPS=32; NL1=1; }
fail=0
log() { echo "$(date '+%F %T') $*"; }

pick_gpu() {  # $1 = GiB needed; waits until a GPU has it; prints the GPU index
  local need_mib=$(( $1 * 1024 )) best
  while true; do
    best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | \
           awk -F, -v n="$need_mib" -v want="$GPU_CHOICE" '($1 == want || want == "auto") && $2 >= n {print $2, $1}' | \
           sort -rn | head -1 | cut -d' ' -f2)
    [ -n "$best" ] && { echo "$best"; return 0; }
    log "no GPU ($GPU_CHOICE) has $1 GiB free; checking again in $((WAIT_S / 60)) min" >&2
    sleep "$WAIT_S"
  done
}

run_step() {  # $1 = label, $2 = GiB needed, rest = command (run with CUDA_VISIBLE_DEVICES set)
  local label="$1" need="$2"; shift 2
  for attempt in $(seq 1 "$RETRIES"); do
    local g; g=$(pick_gpu "$need")
    log "=== $label (attempt $attempt) on GPU $g: $(nvidia-smi -i "$g" --query-gpu=name,memory.free --format=csv,noheader)"
    CUDA_VISIBLE_DEVICES=$g "$@"
    local rc=$?
    [ "$rc" = 0 ] && { log "$label done"; return 0; }
    log "$label stopped (code $rc); retrying in $((RETRY_S / 60)) min, keeping the finished problems"
    sleep "$RETRY_S"
  done
  log "$label FAILED $RETRIES times"; fail=1; return 1
}

exp20() {  # $1 = config overrides for exp20_breadth.py
  python - "$1" <<'PY'
import runpy, sys
import configs.experiment_config as c
exec(sys.argv[1], vars(c))
sys.argv = ["experiments/exp20_breadth.py"]
runpy.run_path("experiments/exp20_breadth.py", run_name="__main__")
PY
}

COMMON="
EXP20_TASKS = ['humaneval']
EXP20_N_HUMANEVAL = $NHE
EXP20_DEVICE = 'cuda:0'
EXP20_MODEL = 'dream'
EXP20_OUTPUT_TAG = '_humaneval_t3b$SFX'
"
run_step "HumanEval, Fast-dLLM gamma 0.8" 17 exp20 "$COMMON
EXP20_BACKEND = 'fastdllm'
EXP20_CONFIG_NAMES = ['one_token_per_step', 'fastdllm_gamma0.8']"
run_step "HumanEval, dLLM-Cache demonstration schedule" 17 exp20 "$COMMON
EXP20_BACKEND = 'dllm_cache'
EXP20_CONFIG_NAMES = ['uncached', 'dllm_cache_demo']"
run_step "Dream drift, GSM8K, $STEPS steps" 17 \
  python experiments/exp2b_drift_gsm8k.py --n "$NDRIFT" --steps "$STEPS" --tag "$SFX"

if [ "$L1" = "1" ]; then
  l1() {  # the GPU comes from run_step through CUDA_VISIBLE_DEVICES
    SKIP_IDLE_CHECK=1 GPU="$CUDA_VISIBLE_DEVICES" PORT=7100 N="$NL1" TAG="n${NL1}${SFX}" \
      bash experiments/run_dasr_smoke.sh || return 1
    python - "outputs/dasr_smoke_n${NL1}${SFX}/report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for k, v in r.items():
    print(f"  {k:16s} {v}")
bad = [k for k, v in r.items() if str(v).startswith("FAIL")]
print("L1:", "all checks passed" if not bad else f"FAILED {bad}")
sys.exit(1 if bad else 0)
PY
  }
  run_step "L1, released runtime vs prototype, $NL1 problems" 28 l1
fi

# the references ran again: they must give the earlier answers (determinism check)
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
[ $fail = 0 ] && log "LAB EXTRAS DONE" || log "LAB EXTRAS FAILED (see above; run the same command again to continue)"
