#!/usr/bin/env bash
# Exp17 on HotpotQA: cloud work saved per split layer (2, 4, 8, 14, 20 of 28) with long prompts,
# split vs cloud-only, Dream on the first 10 HotpotQA questions (128 new tokens), no network.
# Same as run_exp17.sh (GSM8K) otherwise. Needs data/hotpotqa/dev_distractor_first100.jsonl
# (made by run_exp23.sh). Runs in the background and waits until both GPUs are idle:
#   nohup bash experiments/run_exp17_hotpotqa.sh > exp17_hotpotqa.log 2>&1 &      # ~1-2 h
#   SMOKE=1 SKIP_IDLE_CHECK=1 bash experiments/run_exp17_hotpotqa.sh > exp17_hotpotqa_smoke.log 2>&1
#   GPUS=1,2 ...   (first = cloud, second = edge)
# Outputs: outputs/exp17_offloading_{dllm_cache,fastdllm}_dream_hotpotqa_t<tokens>[_smoke]/
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPUS="${GPUS:-1,2}"
export CUDA_VISIBLE_DEVICES="$GPUS"      # cuda:0 = first GPU (cloud), cuda:1 = second GPU (edge)
echo "cloud = GPU ${GPUS%,*}, edge = GPU ${GPUS#*,}"
SMOKE="${SMOKE:-0}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"
[ -s data/hotpotqa/dev_distractor_first100.jsonl ] || { echo "run run_exp23.sh first (HotpotQA data)"; exit 1; }

if [ "${SKIP_IDLE_CHECK:-0}" != "1" ]; then   # wait until every GPU in $GPUS is idle
  while true; do
    busy=""
    for gpu in ${GPUS//,/ }; do
      max_util=0
      for _ in 1 2 3 4 5; do
        u=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
        [ "$u" -gt "$max_util" ] && max_util=$u
        sleep 1
      done
      [ "$max_util" -gt 10 ] && busy="$busy GPU $gpu (${max_util}%)"
    done
    if [ -z "$busy" ]; then echo "$(date '+%F %T') GPUs $GPUS idle, starting."; break; fi
    echo "$(date '+%F %T') busy:$busy; checking again in ${WAIT_SECONDS} s ..."
    sleep "$WAIT_SECONDS"
  done
fi

nvidia-smi pmon -s um -d 5 -o T > "gpu_pmon_exp17_hotpotqa$([ "$SMOKE" = "1" ] && echo _smoke).log" 2>&1 &
PMON_PID=$!
trap 'kill $PMON_PID 2>/dev/null || true' EXIT

run() {  # $1 = label, $2 = Python assignments that override config values
  echo; echo "=== $1  ($(date '+%F %T'))"
  python - "$2" <<'PY'
import runpy
import sys

import configs.experiment_config as c

exec(sys.argv[1], vars(c))
print({k: getattr(c, k) for k in ("EXP17_BACKEND", "EXP17_N_QUESTIONS", "EXP17_NEW_TOKENS",
                                  "EXP17_SPLIT_LAYERS", "EXP17_VARIANT_NAMES",
                                  "EXP17_OUTPUT_TAG")}, flush=True)
sys.argv = ["experiments/exp17_offloading.py"]
runpy.run_path("experiments/exp17_offloading.py", run_name="__main__")
PY
}

COMMON='
EXP17_DATASET = "hotpotqa"
EXP17_EDGE_DEVICE = "cuda:1"
EXP17_CLOUD_DEVICE = "cuda:0"
EXP17_ANCHOR_INTERVAL = 32
EXP17_RTT_MS = 20
EXP17_BANDWIDTHS_MBPS = [10, 100, 1000]
EXP17_EDGE_SLOWDOWN = 3.0
EXP17_RESUME = True
'

if [ "$SMOKE" = "1" ]; then
  SIZE='EXP17_N_QUESTIONS = 2
EXP17_NEW_TOKENS = 64
EXP17_STEPS = 64
EXP17_SPLIT_LAYERS = [4, 14]
EXP17_OUTPUT_TAG = "_smoke"'
else
  SIZE='EXP17_N_QUESTIONS = 10
EXP17_NEW_TOKENS = 128
EXP17_STEPS = 128
EXP17_SPLIT_LAYERS = [2, 4, 8, 14, 20]
EXP17_OUTPUT_TAG = ""'
fi

run "1/2 dLLM-Cache backend" "$COMMON
$SIZE
EXP17_BACKEND = \"dllm_cache\"
EXP17_VARIANT_NAMES = [\"C2_cache_aware\", \"C4_cache_aware_int8\"]"

run "2/2 Fast-dLLM backend" "$COMMON
$SIZE
EXP17_BACKEND = \"fastdllm\"
EXP17_THRESHOLD = 0.9
EXP17_BLOCK_LENGTH = 32
EXP17_VARIANT_NAMES = [\"K2_dual_thr0.9\", \"K3_dual_thr0.9_int8\"]"

echo; echo "Done ($(date '+%F %T'))."
