#!/usr/bin/env bash
# iLLaDA-8B-Instruct (GSAI-ML, 2026) through DASR: the RQ6 runs that LLaDA had, same settings.
#   0. experiments/illada_smoke.py  (one GPU): model/template, mask id 5, the dLLM-Cache hook
#      (full refresh = no cache), our Fast-dLLM DualCache port. Stops here if it FAILs.
#   1. Exp11  dLLM-Cache split, GSM8K, 30 questions, split after layer 4, Kp=50/Kr=7 + adaptive
#      -> outputs/exp11_illada_gsm8k_k4_t256_T0/
#      variants: S0-S4 (split, no cache), C0 (hook check), C1-C6 (cache), A1 (adaptive)
#   2. Exp13  Fast-dLLM split, GSM8K, 30 questions, blocks of 32, thresholds 0.9/0.8/0.7
#      -> outputs/exp13_illada_gsm8k_k4_t256_b32/
#   3. Exp12A quality without a split, GSM8K, 100 questions (one GPU), as LLaDA's Exp12A
#      -> outputs/exp12a_illada_T0/                                   (QUALITY=0 skips it)
#
# Run from dasr1/, smoke first:
#   SMOKE=1 nohup bash experiments/run_illada.sh > illada_smoke.log 2>&1 &
#   nohup bash experiments/run_illada.sh > illada.log 2>&1 &
# SMOKE=1: step 0, then steps 1-2 with 2 questions x 64 tokens (folders end in _smoke);
# step 3 is skipped. Waits until the GPUs in $GPUS are idle (SKIP_IDLE_CHECK=1 to skip).
# The model code runs with trust_remote_code, pinned to the reviewed revision in
# src/illada_support.py (ILLADA_REVISION).
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPUS="${GPUS:-1,2}"
export CUDA_VISIBLE_DEVICES="$GPUS"      # cuda:0 = first GPU (cloud), cuda:1 = second (edge)
echo "cloud = GPU ${GPUS%,*}, edge = GPU ${GPUS#*,}"
SMOKE="${SMOKE:-0}"
QUALITY="${QUALITY:-1}"
SKIP_IDLE_CHECK="${SKIP_IDLE_CHECK:-0}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"

if [ "$SKIP_IDLE_CHECK" != "1" ]; then   # wait until every GPU in $GPUS is idle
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

nvidia-smi pmon -s um -d 5 -o T > "gpu_pmon_illada$([ "$SMOKE" = "1" ] && echo _smoke).log" 2>&1 &
PMON_PID=$!
trap 'kill $PMON_PID 2>/dev/null || true' EXIT

py() {  # $1 = label, $2 = script, $3 = Python assignments that override config values
  echo; echo "=== $1  ($(date '+%F %T'))"
  python - "$2" "$3" <<'PY'
import runpy
import sys

import configs.experiment_config as c

script, overrides = sys.argv[1], sys.argv[2]
exec(overrides, vars(c))
print({k: v for k, v in vars(c).items() if k.startswith(("EXP11_", "EXP12", "EXP13_"))
       and k.split("_", 1)[1] in {"MODEL", "DATASET", "N_QUESTIONS", "NEW_TOKENS", "STEPS",
                                  "VARIANT_NAMES", "OUTPUT_TAG", "ILLADA_CACHE_POLICY"}},
      flush=True)
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
PY
}

echo; echo "=== 0 iLLaDA smoke test  ($(date '+%F %T'))"
if [ "$SMOKE" = "1" ]; then NS=3; else NS=1; fi
CUDA_VISIBLE_DEVICES="${GPUS%,*}" python experiments/illada_smoke.py --n "$NS"

if [ "$SMOKE" = "1" ]; then
  TAG="_smoke"; N=2; T=64
else
  TAG=""; N=30; T=256
fi

py "1/3 dLLM-Cache split, iLLaDA GSM8K" experiments/exp11_dasr_split.py "
EXP11_MODEL = 'illada'
EXP11_DATASET = 'gsm8k'
EXP11_N_QUESTIONS = $N
EXP11_NEW_TOKENS = $T
EXP11_STEPS = $T
EXP11_ILLADA_CACHE_POLICY = ('fixed', 50, 7, 0.25)
EXP11_ILLADA_TEMPERATURE = 0.0
EXP12_BLOCK_LENGTH = 8
EXP11_ADAPTIVE_POLICY = ('adaptive', {'gen_content_commits': 2, 'gen_max_age': 4,
                         'prompt_content_commits': 16, 'prompt_max_age': 32,
                         'eos_frontier_window': 8, 'transfer_ratio': 0.25})
EXP11_SPLIT_LAYER = 4
EXP11_EDGE_DEVICE = 'cuda:1'
EXP11_CLOUD_DEVICE = 'cuda:0'
EXP11_ANCHOR_INTERVAL = 32
EXP11_IDLE_SECONDS = 5.0
EXP11_RESUME = True
EXP11_OVERWRITE = False
EXP11_OUTPUT_TAG = '$TAG'
EXP11_VARIANT_NAMES = ['S0_split_full', 'S1_split_exact_delta', 'S2_split_int8',
                       'S3_split_int8abs', 'S4_split_int4', 'C0_cache_refresh_all',
                       'C1_cache_full', 'C2_cache_aware', 'C3_cache_aware_exact',
                       'C4_cache_aware_int8', 'C5_cache_aware_int8abs', 'C6_cache_aware_int4',
                       'A1_adaptive_cache_aware']"

py "2/3 Fast-dLLM split, iLLaDA GSM8K" experiments/exp13_fastdllm_split.py "
EXP13_MODEL = 'illada'
EXP13_DATASET = 'gsm8k'
EXP13_N_QUESTIONS = $N
EXP13_NEW_TOKENS = $T
EXP13_ILLADA_TEMPERATURE = 0.0
EXP13_BLOCK_LENGTH = 32
EXP13_THRESHOLDS = [0.9, 0.8, 0.7]
EXP13_SPLIT_LAYER = 4
EXP13_EDGE_DEVICE = 'cuda:1'
EXP13_CLOUD_DEVICE = 'cuda:0'
EXP13_ANCHOR_INTERVAL = 32
EXP13_IDLE_SECONDS = 5.0
EXP13_RESUME = True
EXP13_OUTPUT_TAG = '$TAG'
EXP13_VARIANT_NAMES = ['F0_nocache_fixed', 'F1_nocache_thr0.9', 'K1_dual_fixed',
                       'K2_dual_thr0.9', 'K2_dual_thr0.8', 'K2_dual_thr0.7',
                       'K3_dual_thr0.9_int8', 'K4_dual_thr0.9_int8abs', 'K5_dual_thr0.9_int4']"

if [ "$SMOKE" != "1" ] && [ "$QUALITY" = "1" ]; then
  CUDA_VISIBLE_DEVICES="${GPUS%,*}" py "3/3 quality without a split, iLLaDA GSM8K x100" \
    experiments/exp12a_llada_gsm8k_cache.py "
EXP12A_MODEL = 'illada'
EXP12A_N_QUESTIONS = 100
EXP12_NEW_TOKENS = 256
EXP12_STEPS = 256
EXP12_BLOCK_LENGTH = 8
EXP12_TEMPERATURE = 0.0
EXP12A_RESUME = True"
fi

echo; echo "ILLADA ALL DONE  ($(date '+%F %T'))"
