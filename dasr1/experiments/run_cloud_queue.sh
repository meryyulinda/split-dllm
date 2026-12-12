#!/usr/bin/env bash
# The cloud machine's (RTX A6000) part of the December 2026 runs (RUNS_DEC12.md), from dasr1/.
#
#   SMOKE=1 bash experiments/run_cloud_queue.sh > cloud_smoke.log 2>&1     (~30 min, at the start)
#     a quick run of everything below on 1-2 questions, so that a problem shows up before the
#     night; it stops and restarts the two clouds the 3060 uses.
#   nohup bash experiments/run_cloud_queue.sh > cloud_queue.log 2>&1 &
#     waits until the lab watcher has copied the 3060's results here and created ~/work/EDGE_DONE
#     (the 3060 must not load this GPU while the reference measures), then:
#       1. reference edge: R1 with the A6000 as the edge (run_r1r5.sh WHO=a6000_ref), next to
#          the two clouds on this GPU; the cloud waits while the edge computes, so the edge's
#          own time (CUDA events) is not affected. Its energy includes the idle clouds and is
#          not used.
#       2. r1_factor.py: edge factor per backend and split, measured link -> outputs/r2_settings.env
#       3. stops the two clouds (Exp22 starts its own)
#       4. R2: Exp22, one cloud GPU serving several users, Fast-dLLM, with the measured factor:
#          cloud-only, split 4 and split 20; standard link (100 Mbit/s, 20 ms) and the measured
#          link; 1, 2, 4, 8, 12, 16 users; the edge records on this GPU, then replays
#       5. checks that every result is complete, then prints "A6000 QUEUE FINISHED"
#          (or "A6000 QUEUE STOPPED WITH PROBLEMS"); the watcher destroys the machine only after
#          the first and after verifying its own copy.
# Every step's output stays in outputs/; outputs/gpu_monitor_a6000*.csv samples the GPU every 5 s.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
SMOKE="${SMOKE:-0}"
SFX=""; [ "$SMOKE" = "1" ] && SFX="_smoke"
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

bash experiments/gpu_monitor.sh "outputs/gpu_monitor_a6000_queue${SFX}.csv" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

if [ "$SMOKE" != "1" ]; then
  log "waiting for $DONE_FLAG (the 3060's results copied here by the lab watcher)"
  until [ -f "$DONE_FLAG" ]; do sleep 60; done
  log "3060 finished; starting"
fi

# 1. reference edge (R1 on the A6000)
start_clouds
WHO=a6000_ref PARTS=r1 SMOKE=$SMOKE GUARD=none bash experiments/run_r1r5.sh || true
python experiments/check_r1r5.py --who a6000_ref --parts r1 $([ "$SMOKE" = "1" ] && echo --smoke) \
  || fail "reference R1 incomplete"

# 2. factor and measured link
if [ "$SMOKE" = "1" ]; then
  printf 'SLOWDOWN_K4=3\nSLOWDOWN_K20=3\nLINK_MBPS=100\nLINK_RTT_MS=50\n' > outputs/r2_settings_smoke.env
  SETTINGS=outputs/r2_settings_smoke.env
else
  python experiments/r1_factor.py --edge 3060 --ref a6000_ref || fail "r1_factor failed"
  SETTINGS=outputs/r2_settings.env
fi
[ -f "$SETTINGS" ] && source "$SETTINGS"
log "R2 settings: split4 ${SLOWDOWN_K4:-?}x, split20 ${SLOWDOWN_K20:-?}x, link ${LINK_MBPS:-?} Mbit/s ${LINK_RTT_MS:-?} ms"

# 3-4. R2 (Exp22) on this GPU alone
stop_clouds
if [ -n "${SLOWDOWN_K4:-}" ] && [ -n "${LINK_MBPS:-}" ]; then
  M=$(printf '%.0f' "$LINK_MBPS"); R=$(printf '%.0f' "$LINK_RTT_MS")
  export GPU_C=0 GPU_E=0 SKIP_IDLE_CHECK=1 TAG=a6000_r1 LINKS="paper:100:20 measured:$M:$R"
  if [ "$SMOKE" = "1" ]; then     # run_exp22.sh's own smoke: cloud-only and split 4, 1-2 users, 2 questions
    SMOKE=1 SLOWDOWN="$SLOWDOWN_K4" bash experiments/run_exp22.sh
  else
    CONFIGS="cloud_only:0" SLOWDOWN=1 bash experiments/run_exp22.sh
    CONFIGS="split4:4" SLOWDOWN="$SLOWDOWN_K4" bash experiments/run_exp22.sh
    CONFIGS="split20:20" SLOWDOWN="$SLOWDOWN_K20" bash experiments/run_exp22.sh
  fi
  python - "$SMOKE" <<'PY' || fail "R2 incomplete"
import sys
from pathlib import Path
import pandas as pd
smoke = sys.argv[1] == "1"
d = Path("outputs") / ("exp22_multiuser_a6000_r1_smoke" if smoke else "exp22_multiuser_a6000_r1")
f = d / "summary.csv"
if not f.is_file():
    sys.exit(f"R2: no {f}")
s = pd.read_csv(f)
want = ({(c, "paper", u) for c in ("cloud_only", "split4") for u in (1, 2)} if smoke else
        {(c, l, u) for c in ("cloud_only", "split4", "split20") for l in ("paper", "measured")
         for u in (1, 2, 4, 8, 12, 16)})
have = {(r.config, r.link, int(r.users)) for r in s.itertuples()}
missing = sorted(want - have)
print(f"R2: {len(have & want)} of {len(want)} (configuration, link, users) done"
      + (f"; missing {missing[:6]}" if missing else ""))
sys.exit(1 if missing else 0)
PY
else
  fail "no R2 settings; R2 skipped"
fi

if [ "$SMOKE" = "1" ]; then
  start_clouds        # back up for the 3060
  log "CLOUD SMOKE DONE with $problems problem(s)"
elif [ "$problems" = "0" ]; then
  log "A6000 QUEUE FINISHED"
else
  log "A6000 QUEUE STOPPED WITH PROBLEMS ($problems); see above"
fi
