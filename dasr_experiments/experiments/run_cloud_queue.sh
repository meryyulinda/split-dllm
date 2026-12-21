#!/usr/bin/env bash
# The cloud machine's (RTX A6000) part of the December 2026 runs (RUNS_DEC12.md), from dasr_experiments/.
# Emulated edges keep the paper's convention s = 3 (edge 3x slower than an A6000).
#
#   bash experiments/run_cloud_queue.sh start-clouds        the two clouds the 3060 uses
#   nohup bash experiments/run_cloud_queue.sh > cloud_queue.log 2>&1 &
#     waits until the lab watcher has copied the 3060's results here and created ~/work/EDGE_DONE
#     (nothing else may load this GPU while the 3060 is timed), then, on this GPU alone:
#       1. stops the two clouds of the 3060 runs
#       2. Exp22 with dLLM-Cache, quick check first (cloud-only and split 4, 1-2 users,
#          2 questions): one cache state per user (exp22_cloud.py, CacheMux) is new code
#       3. Exp22 with Fast-dLLM (Fig. 3): cloud-only, split 4, split 20; standard link
#          (100 Mbit/s, 20 ms); 1, 2, 4, 8, 12, 16 users; s = 3
#       4. Exp22 with dLLM-Cache, if step 2 passed: cloud-only, split 4, split 20; standard
#          link; 1, 4, 8, 16 users; s = 3; greedy decoding
#       5. checks every result, then prints "A6000 QUEUE FINISHED" (or "A6000 QUEUE STOPPED
#          WITH PROBLEMS": the watcher then keeps the machine)
# Output: outputs/exp22_multiuser_a6000_{dllm_smoke,fast,dllm}/; outputs/gpu_monitor_a6000_queue.csv
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
DONE_FLAG="$HOME/work/EDGE_DONE"
log() { echo "$(date '+%F %T') $*"; }
problems=0
fail() { log "PROBLEM: $*"; problems=$((problems + 1)); }

start_clouds() {
  for spec in "4 7000" "20 7002"; do
    set -- $spec
    pgrep -f "dasr_framework.cloud --split $1 --port $2" > /dev/null && continue
    KEEP=1 SKIP_IDLE_CHECK=1 GPU=0 SPLIT=$1 PORT=$2 nohup bash experiments/run_exp26_cloud.sh \
      > "cloud_k$1.log" 2>&1 &
  done
  for _ in $(seq 1 90); do
    grep -q listening cloud_k4.log 2>/dev/null && grep -q listening cloud_k20.log 2>/dev/null && break
    sleep 10
  done
  grep -h listening cloud_k4.log cloud_k20.log || { fail "clouds did not start"; return 1; }
}
stop_clouds() {
  pkill -f "run_exp26_cloud.sh" 2>/dev/null
  pkill -f "dasr_framework.cloud --split" 2>/dev/null
  sleep 5
}
[ "${1:-}" = "start-clouds" ] && { start_clouds; exit $?; }

check_r2() {  # $1 = folder tag, $2 = users list, $3 = configs ; summary must cover all, answers non-empty
  python - "$@" <<'PY'
import sys
from pathlib import Path
import pandas as pd
tag, users, configs = sys.argv[1], [int(u) for u in sys.argv[2].split(",")], sys.argv[3].split()
f = Path("outputs") / f"exp22_multiuser_{tag}" / "summary.csv"
if not f.is_file():
    sys.exit(f"{tag}: no summary.csv")
s = pd.read_csv(f)
want = {(c, "paper", u) for c in configs for u in users}
have = {(r.config, r.link, int(r.users)) for r in s.itertuples()}
missing = sorted(want - have)
same = s["same_as_one_user"].dropna()
print(f"{tag}: {len(want & have)} of {len(want)} (configuration, link, users) done; accuracy "
      f"{s['acc'].min():.2f}-{s['acc'].max():.2f}; answers same as one user "
      f"{same.mean() if len(same) else float('nan'):.2f}" + (f"; missing {missing[:6]}" if missing else ""))
sys.exit(1 if missing else 0)
PY
}

bash experiments/gpu_monitor.sh "outputs/gpu_monitor_a6000_queue.csv" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

log "waiting for $DONE_FLAG (the 3060's results copied here by the lab watcher)"
until [ -f "$DONE_FLAG" ]; do sleep 60; done
log "3060 finished; starting"
stop_clouds
export GPU_C=0 GPU_E=0 SKIP_IDLE_CHECK=1 SLOWDOWN=3 LINKS="paper:100:20"

log "=== dLLM-Cache multi-user, quick check"
BACKEND=dllm_cache SMOKE=1 TAG=a6000_dllm bash experiments/run_exp22.sh
if check_r2 a6000_dllm_smoke 1,2 "cloud_only split4"; then dllm_ok=1; else dllm_ok=0; fail "dLLM-Cache multi-user check failed; its full run is skipped"; fi

log "=== Fast-dLLM multi-user (Fig. 3)"
BACKEND=fastdllm TAG=a6000_fast USERS=1,2,4,8,12,16 CONFIGS="cloud_only:0 split4:4 split20:20" \
  bash experiments/run_exp22.sh
check_r2 a6000_fast 1,2,4,8,12,16 "cloud_only split4 split20" || fail "Fast-dLLM multi-user incomplete"

if [ "$dllm_ok" = 1 ]; then
  log "=== dLLM-Cache multi-user (Fig. 3)"
  BACKEND=dllm_cache TAG=a6000_dllm USERS=1,4,8,16 CONFIGS="cloud_only:0 split4:4 split20:20" \
    bash experiments/run_exp22.sh
  check_r2 a6000_dllm 1,4,8,16 "cloud_only split4 split20" || fail "dLLM-Cache multi-user incomplete"
fi

if [ "$problems" = "0" ]; then log "A6000 QUEUE FINISHED"
else log "A6000 QUEUE STOPPED WITH PROBLEMS ($problems); see above"; fi
