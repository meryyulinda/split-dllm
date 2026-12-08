#!/usr/bin/env bash
# Watcher on the lab server (from dasr1/): waits until run_exp26_edge.sh on the rented machine
# prints "EXP26 ALL DONE" in LOGFILE, copies the outputs and logs back into this dasr1/, and
# destroys the Vast instance (only if every copy worked). After MAX_HOURS it copies what exists
# and destroys it anyway.
#   PORT=<ssh port> ADDR=<ip> ID=<instance id> nohup bash experiments/vast_exp26_finish.sh > vast_exp26_finish.log 2>&1 &
#   LOGFILE=exp26_edge.log (default; exp26_edge_smoke.log for the smoke run, with KEEP=1 to keep the instance)
set -uo pipefail
: "${PORT:?set PORT}" "${ADDR:?set ADDR}" "${ID:?set ID}"
MAX_HOURS="${MAX_HOURS:-7}"
LOGFILE="${LOGFILE:-exp26_edge.log}"
KEEP="${KEEP:-0}"
KEY="$HOME/.ssh/id_ed25519_meryvast"
REMOTE="work/split-dllm/dasr1"
VASTAI="$(command -v vastai || echo "$HOME/.local/bin/vastai")"
SSH=(ssh -i "$KEY" -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 "root@$ADDR")
log() { echo "$(date '+%F %T') $*"; }

[ "$KEEP" = "1" ] || "$VASTAI" show instances > /dev/null || { log "vastai CLI not working, stopping"; exit 1; }
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
while true; do
  if "${SSH[@]}" "grep -q 'EXP26 ALL DONE' $REMOTE/$LOGFILE" 2>/dev/null; then log "runs finished"; break; fi
  if [ "$(date +%s)" -gt "$deadline" ]; then log "reached ${MAX_HOURS} h, copying what exists"; break; fi
  sleep 120
done
ok=1
mkdir -p outputs "vast_logs/$ID"
copy() {  # $1 remote pattern under dasr1/, $2 local folder; skips patterns with no match
  "${SSH[@]}" "ls -d $REMOTE/$1" > /dev/null 2>&1 || { log "nothing to copy for $1"; return; }
  scp -i "$KEY" -P "$PORT" -o BatchMode=yes -r "root@$ADDR:$REMOTE/$1" "$2" || { log "copy failed: $1"; ok=0; }
}
copy 'outputs/exp26_*' outputs/
copy 'outputs/dasr_smoke_exp26_*' outputs/
copy '*.log' "vast_logs/$ID/"
ls -d outputs/exp26_* outputs/dasr_smoke_exp26_* 2>/dev/null
if [ "$KEEP" = "1" ]; then log "KEEP=1: instance $ID kept"; exit 0; fi
if [ "$ok" = "1" ]; then
  "$VASTAI" destroy instance "$ID" && log "instance $ID destroyed"
else
  log "some copies failed; instance $ID NOT destroyed: check, then vastai destroy instance $ID"
fi
