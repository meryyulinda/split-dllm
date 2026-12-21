#!/usr/bin/env bash
# Runs on a rented A6000 machine, from dasr_experiments/ (after setup_vast_blockcausal.sh):
#   nohup bash experiments/run_vast_blockcausal.sh > vast_all.log 2>&1 &
# RUN_EXP24=0 / RUN_EXP25=0 / RUN_EXP10E=0 skip a run (use the same flags as for the setup).
# None of these runs measures time, so sharing a GPU does not affect their results.
#   2 GPUs: Exp24 (cloud GPU 0, edge GPU 1) and Exp25 (cloud GPU 1, edge GPU 0) together,
#           Exp10E on GPU 0 after Exp24.
#   1 GPU:  edge and cloud layers on the same GPU; Exp24 (about 16 GiB) and Exp10E (about 20 GB)
#           together, then Exp25 (about 31 GiB) alone.
# Ends with "ALL RUNS FINISHED", which vast_blockcausal_finish.sh on the lab server waits for.
set -uo pipefail
cd "$(dirname "$0")/.."
log() { echo "$(date '+%F %T') $*"; }
NGPU=$(nvidia-smi -L | wc -l)
log "$NGPU GPU(s); RUN_EXP24=${RUN_EXP24:-1} RUN_EXP25=${RUN_EXP25:-1} RUN_EXP10E=${RUN_EXP10E:-1}"
nvidia-smi pmon -s um -d 5 -o T > gpu_pmon_vast_blockcausal.log 2>&1 &
PMON=$!
run24() { GPUS=$1 SKIP_WAIT=1 bash experiments/run_exp24.sh > exp24.log 2>&1; log "exp24 exited with $?"; }
run25() { GPUS=$1 SKIP_WAIT=1 bash experiments/run_exp25.sh > exp25.log 2>&1; log "exp25 exited with $?"; }
run10e() { GPU=$1 bash experiments/run_exp10e.sh > exp10e.log 2>&1; log "exp10e exited with $?"; }
if [ "$NGPU" -ge 2 ]; then
  p25=""
  [ "${RUN_EXP25:-1}" = "1" ] && { run25 1,0 & p25=$!; }
  [ "${RUN_EXP24:-1}" = "1" ] && run24 0,1
  [ "${RUN_EXP10E:-1}" = "1" ] && run10e 0
  [ -n "$p25" ] && wait "$p25"
else
  p24=""
  [ "${RUN_EXP24:-1}" = "1" ] && { run24 0 & p24=$!; sleep 120; }   # let Exp24 load first
  [ "${RUN_EXP10E:-1}" = "1" ] && run10e 0
  [ -n "$p24" ] && wait "$p24"
  [ "${RUN_EXP25:-1}" = "1" ] && run25 0
fi
kill "$PMON" 2>/dev/null || true
log "ALL RUNS FINISHED"
