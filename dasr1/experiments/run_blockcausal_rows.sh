#!/usr/bin/env bash
# Shared runner of Exp24 (MODEL=nemotron) and Exp25 (MODEL=llada2); call it through
# run_exp24.sh / run_exp25.sh. Steps:
#   1) download the model at its pinned revision if missing (no GPU needed),
#   2) wait until both GPUs have enough free memory (checked every 5 min; these runs
#      measure rows, bytes and answers, not time, so other jobs on the GPUs are fine),
#   3) smoke test: 2 answers of 64 tokens; stops here if the bf16 split changes a token,
#   4) full run: N answers (default 10) of 256 tokens.
# Outputs: outputs/exp24_nemotron_gsm8k[_smoke]/ or outputs/exp25_llada2_gsm8k[_smoke]/
#   meta.json, runs.csv, steps.csv, summary.csv (+ routing.csv for LLaDA2.0-mini)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?MODEL=nemotron or MODEL=llada2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPUS="${GPUS:-1,2}"                       # first = cloud, second = edge (as in run_exp23.sh)
export CUDA_VISIBLE_DEVICES="$GPUS"
export CLOUD=cuda:0 EDGE=cuda:1
WAIT_SECONDS="${WAIT_SECONDS:-300}"
case "$MODEL" in
  nemotron) PY="${PY:-$HOME/venvs/dasr-nemotron/bin/python}"; REPO=nvidia/Nemotron-Labs-Diffusion-8B
            REV=16c67f0560b912e93e0cabb6e0c4f5c3086d95fc; NEED_CLOUD=24000; NEED_EDGE=8000; TAG=exp24 ;;
  llada2)   PY="${PY:-$HOME/venvs/dasr-llada2/bin/python}";   REPO=inclusionAI/LLaDA2.0-mini
            REV=dad945cac317da394b390f82c7b40691d8a881ed; NEED_CLOUD=40000; NEED_EDGE=10000; TAG=exp25 ;;
  *) echo "MODEL must be nemotron or llada2"; exit 1 ;;
esac
[ -x "$PY" ] || { echo "missing $PY; run: bash envs/setup_blockcausal_envs.sh"; exit 1; }

echo "$(date '+%F %T') $TAG: $REPO @ $REV"
"$PY" -c "from huggingface_hub import snapshot_download as s; print('model files in', s('$REPO', revision='$REV'))"

if [ "${SKIP_WAIT:-0}" != "1" ]; then
  cloud_gpu=${GPUS%%,*}; edge_gpu=${GPUS##*,}
  while true; do
    fc=$(nvidia-smi -i "$cloud_gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    fe=$(nvidia-smi -i "$edge_gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$fc" -ge "$NEED_CLOUD" ] && [ "$fe" -ge "$NEED_EDGE" ]; then
      echo "$(date '+%F %T') free memory: cloud GPU $cloud_gpu ${fc} MiB, edge GPU $edge_gpu ${fe} MiB; starting."
      break
    fi
    echo "$(date '+%F %T') waiting: need ${NEED_CLOUD}/${NEED_EDGE} MiB free, have ${fc}/${fe}; again in ${WAIT_SECONDS} s ..."
    sleep "$WAIT_SECONDS"
  done
fi

echo; echo "=== smoke test ($(date '+%F %T'))"
SMOKE=1 MODEL="$MODEL" "$PY" experiments/exp24_25_blockcausal_rows.py
echo; echo "=== full run ($(date '+%F %T'))"
SMOKE=0 MODEL="$MODEL" "$PY" experiments/exp24_25_blockcausal_rows.py
echo "$(date '+%F %T') $TAG done"
