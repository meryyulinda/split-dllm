#!/usr/bin/env bash
# Watcher on the lab server (from dasr1/) for the rented RTX 3060 of R1 / R5.
#   * every SYNC_MIN minutes it copies the results so far into this dasr1/ (outputs/ and logs),
#     so a lost machine loses at most SYNC_MIN minutes of work;
#   * every minute it reads the Vast credit and the instance's price. When the credit would
#     not last RESERVE_H more hours, or falls below MIN_CREDIT dollars, it copies everything
#     and destroys the instance at once;
#   * when the run prints "ALL RUNS FINISHED" (or after MAX_HOURS) it copies and destroys.
# Bandwidth is billed on top of the hourly price, so MIN_CREDIT keeps a margin for it.
#   PORT=<ssh port> ADDR=<ip> ID=<instance id> nohup bash experiments/vast_r1r5_watch.sh > vast_r1r5_watch.log 2>&1 &
# Options: MIN_CREDIT=0.60 RESERVE_H=1 SYNC_MIN=20 MAX_HOURS=24
set -uo pipefail
: "${PORT:?set PORT}" "${ADDR:?set ADDR}" "${ID:?set ID}"
MIN_CREDIT="${MIN_CREDIT:-0.60}"; RESERVE_H="${RESERVE_H:-1}"
SYNC_MIN="${SYNC_MIN:-20}"; MAX_HOURS="${MAX_HOURS:-24}"
KEY="$HOME/.ssh/id_ed25519_meryvast"
REMOTE="work/split-dllm/dasr1"
VASTAI="$(command -v vastai || echo "$HOME/.local/bin/vastai")"
SSH=(ssh -i "$KEY" -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 "root@$ADDR")
log() { echo "$(date '+%F %T') $*"; }

credit_and_price() {  # prints "<credit $> <price $/h>" or nothing if the CLI fails
  "$VASTAI" show user --raw 2>/dev/null > /tmp/vast_user.json || return 1
  "$VASTAI" show instance "$ID" --raw 2>/dev/null > /tmp/vast_inst.json || return 1
  python3 - <<'PY'
import json
u = json.load(open("/tmp/vast_user.json"))
i = json.load(open("/tmp/vast_inst.json"))
if isinstance(i, list):
    i = i[0]
credit = u.get("credit", u.get("balance"))
print(f"{float(credit):.4f} {float(i.get('dph_total') or 0):.4f}")
PY
}

sync() {  # copy results and logs; returns non-zero if a copy failed
  local ok=0
  mkdir -p outputs "vast_logs/$ID"
  for pat in 'outputs/exp26_traces_r1_3060*' 'outputs/exp26_traces_r5_3060*'; do
    "${SSH[@]}" "ls -d $REMOTE/$pat" > /dev/null 2>&1 || continue
    scp -q -i "$KEY" -P "$PORT" -o BatchMode=yes -r "root@$ADDR:$REMOTE/$pat" outputs/ || ok=1
  done
  scp -q -i "$KEY" -P "$PORT" -o BatchMode=yes "root@$ADDR:$REMOTE/r1r5_*.log" "vast_logs/$ID/" 2>/dev/null
  scp -q -i "$KEY" -P "$PORT" -o BatchMode=yes "root@$ADDR:setup.log" "vast_logs/$ID/" 2>/dev/null
  return $ok
}

finish() {  # $1 = reason
  log "$1: copying the results and destroying instance $ID"
  local tries=0
  until sync; do
    tries=$((tries + 1))
    [ $tries -ge 3 ] && { log "copy failed 3 times; destroying anyway (last good copy kept)"; break; }
    sleep 20
  done
  ls -d outputs/exp26_traces_r1_3060* outputs/exp26_traces_r5_3060* 2>/dev/null
  if echo y | "$VASTAI" destroy instance "$ID"; then
    log "instance $ID destroyed"
  else
    log "destroy FAILED; destroy it yourself NOW: vastai destroy instance $ID"
  fi
  exit 0
}

cp_out=$(credit_and_price) || { log "vastai CLI not working (vastai show user / show instance); stopping"; exit 1; }
"${SSH[@]}" true || { log "cannot ssh to root@$ADDR:$PORT; stopping (instance NOT destroyed)"; exit 1; }
log "watching instance $ID | credit \$$(echo "$cp_out" | cut -d' ' -f1), price \$$(echo "$cp_out" | cut -d' ' -f2)/h | stop below \$$MIN_CREDIT or ${RESERVE_H} h of credit | sync every ${SYNC_MIN} min"
log "check: the credit above must equal the balance shown in the Vast console"
start=$(date +%s); last_sync=0
while true; do
  now=$(date +%s)
  if "${SSH[@]}" "grep -q 'ALL RUNS FINISHED' $REMOTE/r1r5_edge.log" 2>/dev/null; then
    finish "runs finished"
  fi
  if cp_out=$(credit_and_price); then
    read -r credit price <<< "$cp_out"
    if python3 -c "import sys; c,p,m,r=map(float,sys.argv[1:]); sys.exit(0 if c < m or c < p*r else 1)" \
         "$credit" "$price" "$MIN_CREDIT" "$RESERVE_H"; then
      finish "credit low (\$$credit at \$$price/h)"
    fi
  else
    log "could not read the credit this minute"
  fi
  if [ $((now - last_sync)) -ge $((SYNC_MIN * 60)) ]; then
    if sync; then log "synced (credit \$${credit:-?})"; else log "sync incomplete; will retry"; fi
    last_sync=$now
  fi
  [ $((now - start)) -ge $((MAX_HOURS * 3600)) ] && finish "reached ${MAX_HOURS} h"
  sleep 60
done
