#!/usr/bin/env bash
# Clean rerun of Exp19 (plain per-row INT8 and group-wise INT4 rows) on a rented 2x A6000
# machine, after setup_vast_exp19.sh. The lab run of Exp19 shared its cloud GPU with another
# job, so its latencies were derived from clean runs of the same computation. This rerun
# measures them directly, together with energy.
# Each workload also reruns its bf16 references on the same machine (static split S0 and DASR C2
# for dLLM-Cache, F0 and K2 for Fast-dLLM), so the quantized rows can be compared with bf16
# rows measured on the same GPUs.
#   dLLM-Cache backend (Exp11 script): Dream GSM8K (30), LLaDA GSM8K (30)
#   Fast-dLLM backend (Exp13 script):  Dream GSM8K (30), LLaDA GSM8K (30)
# Run from dasr_experiments/ (cloud = GPU 0, edge = GPU 1); it runs on its own, so you can log out:
#   SMOKE=1 bash experiments/run_vast_exp19.sh > vast_exp19_smoke.log 2>&1      # about 10 min
#   nohup bash experiments/run_vast_exp19.sh > vast_exp19.log 2>&1 &            # about 2.5 h
# Outputs: outputs/exp11_*_baselines_vast[_smoke]/, outputs/exp13_*_baselines_vast[_smoke]/,
# gpu_pmon_exp19_vast[_smoke].log (every GPU process every 5 s, to show that nothing else ran).
# Ends with "ALL RUNS FINISHED", which vast_exp19_finish.sh on the lab server waits for.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPUS:-0,1}"   # cuda:0 = cloud, cuda:1 = edge
SMOKE="${SMOKE:-0}"
log() { echo "$(date '+%F %T') $*"; }

if [ "$SMOKE" = "1" ]; then
  TAG="_baselines_vast_smoke"; N=2; T=64
else
  TAG="_baselines_vast"; N=30; T=256
fi
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm,driver_version --format=csv
nvidia-smi pmon -s um -d 5 -o T > "gpu_pmon_exp19_vast$([ "$SMOKE" = "1" ] && echo _smoke).log" 2>&1 &
PMON=$!
trap 'kill $PMON 2>/dev/null || true' EXIT

py() {  # $1 = label, $2 = script, $3 = Python assignments that override config values
  log "=== $1"
  python - "$2" "$3" <<'PY'
import runpy
import sys

import configs.experiment_config as c

script, overrides = sys.argv[1], sys.argv[2]
exec(overrides, vars(c))
print({k: v for k, v in vars(c).items() if k.startswith(("EXP11_", "EXP13_"))
       and k.split("_", 1)[1] in {"MODEL", "DATASET", "N_QUESTIONS", "NEW_TOKENS", "STEPS",
                                  "VARIANT_NAMES", "OUTPUT_TAG"}}, flush=True)
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
PY
  log "$1 exited with $?"
}

E11="
EXP11_SPLIT_LAYER = 4
EXP11_EDGE_DEVICE = 'cuda:1'
EXP11_CLOUD_DEVICE = 'cuda:0'
EXP11_ANCHOR_INTERVAL = 32
EXP11_RESUME = True
EXP11_OVERWRITE = False
EXP11_OUTPUT_TAG = '$TAG'
EXP11_DATASET = 'gsm8k'
EXP11_N_QUESTIONS = $N
EXP11_NEW_TOKENS = $T
EXP11_STEPS = $T
EXP11_VARIANT_NAMES = ['S0_split_full', 'S3_split_int8abs', 'S4_split_int4',
                       'C2_cache_aware', 'C5_cache_aware_int8abs', 'C6_cache_aware_int4']
"
E13="
EXP13_BLOCK_LENGTH = 32
EXP13_THRESHOLDS = [0.9]
EXP13_SPLIT_LAYER = 4
EXP13_EDGE_DEVICE = 'cuda:1'
EXP13_CLOUD_DEVICE = 'cuda:0'
EXP13_ANCHOR_INTERVAL = 32
EXP13_RESUME = True
EXP13_OUTPUT_TAG = '$TAG'
EXP13_DATASET = 'gsm8k'
EXP13_N_QUESTIONS = $N
EXP13_NEW_TOKENS = $T
EXP13_VARIANT_NAMES = ['F0_nocache_fixed', 'K2_dual_thr0.9', 'K4_dual_thr0.9_int8abs',
                       'K5_dual_thr0.9_int4']
"

py "1/4 dLLM-Cache, Dream GSM8K" experiments/exp11_dasr_split.py "$E11
EXP11_MODEL = 'dream'"
py "2/4 dLLM-Cache, LLaDA GSM8K" experiments/exp11_dasr_split.py "$E11
EXP11_MODEL = 'llada'"
py "3/4 Fast-dLLM, Dream GSM8K" experiments/exp13_fastdllm_split.py "$E13
EXP13_MODEL = 'dream'"
py "4/4 Fast-dLLM, LLaDA GSM8K" experiments/exp13_fastdllm_split.py "$E13
EXP13_MODEL = 'llada'"

log "=== emulated latency for the Exp11 folders"
for d in outputs/exp11_*"$TAG"; do
  python experiments/exp11b_network_emulation.py "$d" > /dev/null && echo "  $d"
done
log "=== accuracy and uplink per variant"
for d in outputs/exp1[13]_*"$TAG"; do
  echo "--- $d"
  python -c "import pandas as pd,sys; s=pd.read_csv(sys.argv[1]); print(s[[c for c in s.columns if c in ('variant','runs','n','acc','mean_up_mb','up_mb')]].to_string(index=False))" "$d/summary_by_variant.csv" 2>/dev/null || echo "  (no summary)"
done
log "ALL RUNS FINISHED"
