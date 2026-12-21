#!/usr/bin/env bash
# Exp10E: prompt-tail correction on the first 30 HotpotQA questions (replaces the 12 authored
# cases of Exp10B in RQ3). Dream, official dLLM-Cache adapter, one GPU, about 20 GB.
# Measures answers, not time, so other jobs on the GPU are fine; it waits only for free memory.
#   nohup bash experiments/run_exp10e.sh > exp10e.log 2>&1 &
#   GPU=1 ... (default 2); NEED_MIB=... (default 22000); re-running resumes finished questions.
#   SMOKE=1: smoke test on the first 2 questions only, into outputs/exp10e_hotpotqa_T0.1_smoke/
# Output: outputs/exp10e_hotpotqa_T0.1/
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU="${GPU:-2}"
export CUDA_VISIBLE_DEVICES="$GPU"
NEED_MIB="${NEED_MIB:-22000}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"
[ -s data/hotpotqa/dev_distractor_first100.jsonl ] || \
  python -c "from src.hotpotqa import prepare_from_hub; print(prepare_from_hub('data/hotpotqa/dev_distractor_first100.jsonl', 100), 'questions kept')"
while true; do
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$free" -ge "$NEED_MIB" ]; then echo "$(date '+%F %T') GPU $GPU has ${free} MiB free, starting."; break; fi
  echo "$(date '+%F %T') GPU $GPU has ${free} MiB free, need ${NEED_MIB}; again in ${WAIT_SECONDS} s ..."
  sleep "$WAIT_SECONDS"
done
python experiments/exp10e_prompt_tail_hotpotqa.py
echo "$(date '+%F %T') exp10e done${SMOKE:+ (SMOKE=$SMOKE)}"
