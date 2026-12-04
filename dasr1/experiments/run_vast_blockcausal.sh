#!/usr/bin/env bash
# Runs on the rented 2x A6000 machine, from dasr1/ (after setup_vast_blockcausal.sh):
#   nohup bash experiments/run_vast_blockcausal.sh > vast_all.log 2>&1 &
# Exp24 (cloud GPU 0, edge GPU 1) and Exp25 (cloud GPU 1, edge GPU 0) run at the same time
# (about 23 GB and 37 GB per GPU); Exp10E (Dream, about 20 GB) runs on GPU 0 after Exp24.
# None of them measures time, so sharing the GPUs does not affect their results.
# RUN_EXP24=0 / RUN_EXP25=0 / RUN_EXP10E=0 skip a run. Ends with "ALL RUNS FINISHED",
# which vast_blockcausal_finish.sh on the lab server waits for.
set -uo pipefail
cd "$(dirname "$0")/.."
log() { echo "$(date '+%F %T') $*"; }
nvidia-smi pmon -s um -d 5 -o T > gpu_pmon_vast_blockcausal.log 2>&1 &
PMON=$!
p24=""; p25=""
if [ "${RUN_EXP24:-1}" = "1" ]; then
  GPUS=0,1 SKIP_WAIT=1 bash experiments/run_exp24.sh > exp24.log 2>&1 & p24=$!; log "exp24 started"
fi
if [ "${RUN_EXP25:-1}" = "1" ]; then
  GPUS=1,0 SKIP_WAIT=1 bash experiments/run_exp25.sh > exp25.log 2>&1 & p25=$!; log "exp25 started"
fi
if [ -n "$p24" ]; then wait "$p24"; log "exp24 exited with $?"; fi
if [ "${RUN_EXP10E:-1}" = "1" ]; then
  GPU=0 bash experiments/run_exp10e.sh > exp10e.log 2>&1; log "exp10e exited with $?"
fi
if [ -n "$p25" ]; then wait "$p25"; log "exp25 exited with $?"; fi
kill "$PMON" 2>/dev/null || true
log "ALL RUNS FINISHED"
