#!/usr/bin/env bash
# T3 (December 2026, RUNS_DEC12.md): the Fast-dLLM half of Table 3, decoding threshold gamma on
# the first 100 GSM8K problems, accuracy only (one GPU, timing not measured, so the GPU may be
# shared, but NOT one of the timing runs' GPUs 1 and 2, whose guard would pause them).
#   Dream: one token per step (reference, again) and gamma = 0.8; gamma 0.9, INT8 and 0.7 are
#          in outputs/exp20_breadth_fastdllm_dream
#   LLaDA: one token per step (reference), gamma = 0.9, 0.8, 0.7
#   GPU=0 nohup bash experiments/run_t3_lab.sh > t3.log 2>&1 &        # ~4-5 h; needs ~17 GB free
#   SMOKE=1 GPU=0 bash experiments/run_t3_lab.sh > t3_smoke.log 2>&1   # 2 problems
# Outputs: outputs/exp20_breadth_fastdllm_dream_gamma[_smoke]/, outputs/exp20_breadth_fastdllm_llada[_smoke]/
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
N=100; SFX=""
[ "${SMOKE:-0}" = "1" ] && { N=2; SFX="_smoke"; }
py() {  # $1 = label, $2 = config overrides
  echo "$(date '+%F %T') === $1"
  python - "$2" <<'PY'
import runpy, sys
import configs.experiment_config as c
exec(sys.argv[1], vars(c))
sys.argv = ["experiments/exp20_breadth.py"]
runpy.run_path("experiments/exp20_breadth.py", run_name="__main__")
PY
  echo "$(date '+%F %T') $1 exited with $?"
}
COMMON="
EXP20_BACKEND = 'fastdllm'
EXP20_TASKS = ['gsm8k']
EXP20_N_GSM8K = $N
EXP20_DEVICE = 'cuda:0'
"
py "T3 Dream, gamma 0.8" "$COMMON
EXP20_MODEL = 'dream'
EXP20_OUTPUT_TAG = '_gamma$SFX'
EXP20_CONFIG_NAMES = ['one_token_per_step', 'fastdllm_gamma0.8']"
py "T3 LLaDA, gamma 0.9 / 0.8 / 0.7" "$COMMON
EXP20_MODEL = 'llada'
EXP20_OUTPUT_TAG = '$SFX'
EXP20_CONFIG_NAMES = ['one_token_per_step', 'fastdllm', 'fastdllm_gamma0.8', 'fastdllm_gamma0.7']"
echo "$(date '+%F %T') T3 done"
