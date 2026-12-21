#!/usr/bin/env bash
# Watcher on the lab server (from dasr_experiments/): waits until run_vast_exp19.sh on the rented machine
# prints "ALL RUNS FINISHED" in vast_exp19.log, copies outputs and logs back into this dasr_experiments/,
# and destroys the Vast instance. After MAX_HOURS it copies what exists and destroys it anyway.
# Logs go to vast_logs/<instance id>/.
#   PORT=<ssh port> ADDR=<ip> ID=<instance id> nohup bash experiments/vast_exp19_finish.sh > vast_exp19_finish.log 2>&1 &
set -uo pipefail
: "${PORT:?set PORT}" "${ADDR:?set ADDR}" "${ID:?set ID}"
MAX_HOURS="${MAX_HOURS:-5}"
KEY="$HOME/.ssh/id_ed25519_meryvast"
REMOTE="work/split-dllm/dasr_experiments"
VASTAI="$(command -v vastai || echo "$HOME/.local/bin/vastai")"
SSH=(ssh -i "$KEY" -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 "root@$ADDR")
log() { echo "$(date '+%F %T') $*"; }

"$VASTAI" show instances > /dev/null || { log "vastai CLI not working, stopping"; exit 1; }
"${SSH[@]}" true || { log "cannot ssh to root@$ADDR:$PORT, stopping (instance NOT destroyed)"; exit 1; }
log "watching instance $ID"
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
while true; do
  if "${SSH[@]}" "grep -q 'ALL RUNS FINISHED' $REMOTE/vast_exp19.log" 2>/dev/null; then
    log "runs finished"; break
  fi
  if [ "$(date +%s)" -gt "$deadline" ]; then log "reached ${MAX_HOURS} h, copying what exists"; break; fi
  sleep 300
done

ok=1
mkdir -p outputs "vast_logs/$ID"
copy() {  # $1 = remote pattern under dasr_experiments/, $2 = local folder; skips patterns with no match
  "${SSH[@]}" "ls -d $REMOTE/$1" > /dev/null 2>&1 || { log "nothing to copy for $1"; return; }
  scp -i "$KEY" -P "$PORT" -o BatchMode=yes -r "root@$ADDR:$REMOTE/$1" "$2" || { log "copy failed: $1"; ok=0; }
}
copy 'outputs/exp1[13]_*_baselines_vast*' outputs/
copy '*.log' "vast_logs/$ID/"
copy '../../../setup.log' "vast_logs/$ID/"
ls -d outputs/exp1[13]_*_baselines_vast* 2>/dev/null
if [ "$ok" = "1" ]; then
  # vastai asks for confirmation; without a terminal the prompt fails, so answer it here
  if echo y | "$VASTAI" destroy instance "$ID"; then
    log "instance $ID destroyed"
  else
    log "destroy FAILED; destroy it yourself: vastai destroy instance $ID"
  fi
else
  log "some copies failed; instance $ID NOT destroyed, check and destroy it yourself: vastai destroy instance $ID"
fi
