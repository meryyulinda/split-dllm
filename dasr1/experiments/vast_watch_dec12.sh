#!/usr/bin/env bash
# Lab watcher for the two rented machines of the December 2026 runs (RUNS_DEC12.md), from dasr1/.
# It uses no GPU. Every minute it reads the Vast credit and the machines' prices, and:
#   * copies the results of both machines to this disk every SYNC_MIN minutes, every
#     FAST_SYNC_MIN minutes once the credit is getting low;
#   * when the credit would not last RESERVE_H more hours (or falls below MIN_CREDIT), or after
#     MAX_HOURS: copies the results of both machines at once, in parallel (results first, logs
#     only if time allows), then destroys both;
#   * EDGE (3060) finished = its log says "ALL RUNS FINISHED" (printed only after its own check)
#     AND the copy on this disk passes the same check (check_r1r5.py). Then it copies the 3060's
#     results to the cloud machine, creates ~/work/EDGE_DONE there (which starts the cloud's
#     queue), checks that the flag exists, and destroys the 3060;
#   * CLOUD (A6000) finished = its queue log says "A6000 QUEUE FINISHED" AND the copy here
#     passes the checks (reference R1 complete, R2 complete, r2_settings.env present). Then it
#     destroys the A6000 and stops;
#   * a machine whose run stopped with problems, or on which no job is running any more, is
#     KEPT (logged as STALLED / STOPPED) so the run can be continued; the credit rules still apply.
#
#   EDGE_ID=<id> EDGE_ADDR=<ip> EDGE_PORT=<ssh port> CLOUD_ID=<id> CLOUD_ADDR=<ip> CLOUD_PORT=<ssh port> \
#     nohup bash experiments/vast_watch_dec12.sh > vast_watch_dec12.log 2>&1 &
# Options: MIN_CREDIT=0.60 RESERVE_H=1 SYNC_MIN=20 FAST_SYNC_MIN=5 MAX_HOURS=30 STALL_MIN=30
# Results land in outputs/ (the cloud machine's shared cloud logs in outputs/cloud_logs_a6000/),
# logs in vast_logs/<id>/ (not committed: they can hold addresses).
set -uo pipefail
cd "$(dirname "$0")/.."
: "${EDGE_ID:?}" "${EDGE_ADDR:?}" "${EDGE_PORT:?}" "${CLOUD_ID:?}" "${CLOUD_ADDR:?}" "${CLOUD_PORT:?}"
MIN_CREDIT="${MIN_CREDIT:-0.60}"; RESERVE_H="${RESERVE_H:-1}"
SYNC_MIN="${SYNC_MIN:-20}"; FAST_SYNC_MIN="${FAST_SYNC_MIN:-5}"
MAX_HOURS="${MAX_HOURS:-30}"; STALL_MIN="${STALL_MIN:-30}"; LOOP_S="${LOOP_S:-60}"
KEY="${KEY:-$HOME/.ssh/id_ed25519_meryvast}"
PY="${PY:-python}"      # the lab env's Python (pandas)
VASTAI="${VASTAI:-$(command -v vastai || echo "$HOME/.local/bin/vastai")}"
REMOTE="work/split-dllm/dasr1"
log() { echo "$(date '+%F %T') $*"; }
sshx() {  # $1 = edge|cloud, rest = remote command
  local who="$1"; shift
  local addr port
  if [ "$who" = edge ]; then addr=$EDGE_ADDR; port=$EDGE_PORT; else addr=$CLOUD_ADDR; port=$CLOUD_PORT; fi
  ssh -i "$KEY" -p "$port" -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 \
      -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new "root@$addr" "$@"
}

EDGE_RESULTS='outputs/exp26_traces_r1_3060* outputs/exp26_traces_r5_3060* outputs/link_probe_3060*.csv outputs/gpu_monitor_3060*.csv outputs/env_3060*.txt outputs/env_edge.txt outputs/edge_power_limit_3060.txt'
EDGE_LOGS='r1r5_*.log tunnel.log ../../setup.log'
CLOUD_RESULTS='outputs/exp26_traces_r1_a6000_ref* outputs/exp22_multiuser_a6000_r1* outputs/r1_factor.csv outputs/r2_settings*.env outputs/gpu_monitor_a6000*.csv outputs/env_a6000_ref*.txt outputs/env_cloud.txt outputs/edge_power_limit_a6000_ref.txt outputs/dasr_cloud_logs outputs/exp22_cloud_logs'
CLOUD_LOGS='cloud_queue.log cloud_smoke.log cloud_k4.log cloud_k20.log exp22_cloud_*.log exp22_relay_*.log gpu_pmon_exp22_*.log gpu_pmon_exp26_*.log ../../setup.log'

pull() {  # $1 = edge|cloud, $2 = results|logs, $3 = timeout s ; tar over ssh, only paths that exist
  local who="$1" what="$2" t="$3" pats dest id xform=()
  if [ "$who" = edge ]; then id=$EDGE_ID; [ "$what" = results ] && pats=$EDGE_RESULTS || pats=$EDGE_LOGS
  else id=$CLOUD_ID; [ "$what" = results ] && pats=$CLOUD_RESULTS || pats=$CLOUD_LOGS; fi
  if [ "$what" = results ]; then
    dest=.
    # the cloud machine's shared cloud logs go to their own folder, not over the lab's own logs
    [ "$who" = cloud ] && xform=(--transform 's,^outputs/\(dasr_cloud_logs\|exp22_cloud_logs\),outputs/cloud_logs_a6000/\1,')
  else
    dest="vast_logs/$id"; mkdir -p "$dest"
    xform=(--transform 's,^.*/,,')
  fi
  timeout "$t" bash -c "$(declare -f sshx); $(declare -p KEY EDGE_ADDR EDGE_PORT CLOUD_ADDR CLOUD_PORT); \
    sshx $who 'cd $REMOTE && p=\$(ls -d $pats 2>/dev/null); if [ -n \"\$p\" ]; then tar czf - \$p 2>/dev/null; else tar czf - --files-from /dev/null; fi'" \
    | tar xzf - -C "$dest" ${xform[@]+"${xform[@]}"} 2>/dev/null
  local rc=("${PIPESTATUS[@]}")
  [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ]
}
sync_machine() {  # $1 = edge|cloud ; results then logs
  pull "$1" results 900 && { pull "$1" logs 300 || true; }
}

credit_state() {  # prints "<credit> <total $/h> <edge status> <cloud status>"
  "$VASTAI" show user --raw > /tmp/vast_user_$$.json 2>/dev/null || return 1
  "$VASTAI" show instances --raw > /tmp/vast_inst_$$.json 2>/dev/null || return 1
  python3 - /tmp/vast_user_$$.json /tmp/vast_inst_$$.json "$EDGE_ID" "$CLOUD_ID" <<'PY'
import json, sys
u = json.load(open(sys.argv[1])); inst = json.load(open(sys.argv[2]))
if isinstance(inst, dict):
    inst = inst.get("instances", [inst])
credit = u.get("credit", u.get("balance"))
by_id = {str(i.get("id")): i for i in inst}
price, st = 0.0, []
for iid in sys.argv[3:5]:
    i = by_id.get(str(iid))
    if i is None:
        st.append("gone")
    else:
        price += float(i.get("dph_total") or 0)
        st.append(str(i.get("actual_status") or i.get("cur_state") or "?"))
print(f"{float(credit):.4f} {price:.4f} {st[0]} {st[1]}")
PY
}

destroy() {  # $1 = id ; tries 3 times and checks that it is gone
  local id="$1"
  for _ in 1 2 3; do
    echo y | "$VASTAI" destroy instance "$id" > /dev/null 2>&1
    sleep 10
    "$VASTAI" show instances --raw 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); d=d.get('instances',d) if isinstance(d,dict) else d; sys.exit(0 if all(str(i.get('id'))!='$id' for i in d) else 1)" \
      && { log "instance $id destroyed"; return 0; }
  done
  log "DESTROY FAILED for $id: destroy it yourself NOW: vastai destroy instance $id"; return 1
}

verify_edge() { "$PY" experiments/check_r1r5.py --who 3060 --root outputs; }
verify_cloud() {
  "$PY" experiments/check_r1r5.py --who a6000_ref --parts r1 --root outputs || return 1
  [ -s outputs/r2_settings.env ] || { echo "no outputs/r2_settings.env"; return 1; }
  "$PY" - <<'PY'
import sys
from pathlib import Path
import pandas as pd
f = Path("outputs/exp22_multiuser_a6000_r1/summary.csv")
if not f.is_file():
    sys.exit("R2: no summary.csv")
s = pd.read_csv(f)
want = {(c, l, u) for c in ("cloud_only", "split4", "split20") for l in ("paper", "measured")
        for u in (1, 2, 4, 8, 12, 16)}
missing = sorted(want - {(r.config, r.link, int(r.users)) for r in s.itertuples()})
print(f"R2 copy: {len(want) - len(missing)} of {len(want)} done" + (f"; missing {missing[:5]}" if missing else ""))
sys.exit(1 if missing else 0)
PY
}

hurry_and_destroy() {  # $1 = reason
  log "$1: copying results of the live machines NOW (in parallel), then destroying them"
  local pids=()
  [ "$edge_alive" = 1 ] && { pull edge results 240 & pids+=($!); }
  [ "$cloud_alive" = 1 ] && { pull cloud results 240 & pids+=($!); }
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || log "a results copy did not finish (last good copy kept)"; done
  [ "$edge_alive" = 1 ] && { pull edge logs 50 || true; }
  [ "$cloud_alive" = 1 ] && { pull cloud logs 50 || true; }
  [ "$edge_alive" = 1 ] && destroy "$EDGE_ID" && edge_alive=0
  [ "$cloud_alive" = 1 ] && destroy "$CLOUD_ID" && cloud_alive=0
  ls -d outputs/exp26_traces_r1_3060* outputs/exp26_traces_r5_3060* outputs/exp26_traces_r1_a6000_ref* \
        outputs/exp22_multiuser_a6000_r1* 2>/dev/null
  exit 0
}

edge_finished() {
  log "3060 says ALL RUNS FINISHED: copying and verifying its results here"
  local ok=0
  for _ in 1 2 3; do
    if sync_machine edge && verify_edge; then ok=1; break; fi
    log "the copy here does not pass the check yet; copying again in 30 s"; sleep 30
  done
  if [ "$ok" != 1 ]; then
    log "3060 results NOT verified here after 3 copies: 3060 KEPT, cloud queue NOT started; check by hand"
    edge_hold=1; return
  fi
  log "3060 results verified here; copying them to the cloud machine"
  local p; p=$(ls -d $EDGE_RESULTS 2>/dev/null)
  if tar czf - $p | sshx cloud "cd $REMOTE && tar xzf -" && sshx cloud "touch ~/work/EDGE_DONE && test -f ~/work/EDGE_DONE"; then
    log "EDGE_DONE created on the cloud machine: its queue starts"
    destroy "$EDGE_ID" && edge_alive=0
  else
    log "could not copy to the cloud machine; 3060 KEPT, will retry next minute"
  fi
}

cloud_finished() {
  log "A6000 says QUEUE FINISHED: copying and verifying its results here"
  local ok=0
  for _ in 1 2 3; do
    if sync_machine cloud && verify_cloud; then ok=1; break; fi
    log "the copy here does not pass the checks yet; copying again in 30 s"; sleep 30
  done
  if [ "$ok" = 1 ]; then
    destroy "$CLOUD_ID" && cloud_alive=0
    log "all done: results in outputs/, logs in vast_logs/"; exit 0
  fi
  log "A6000 results NOT verified here after 3 copies: A6000 KEPT; check by hand"; cloud_hold=1
}

# ------------------------------------------------------------------ start
state=$(credit_state) || { log "vastai CLI not working (show user / show instances); stopping"; exit 1; }
read -r credit price est cst <<< "$state"
edge_alive=1; cloud_alive=1
[ "$est" = gone ] && edge_alive=0      # e.g. the watcher restarted after the 3060 was destroyed
[ "$cst" = gone ] && cloud_alive=0
[ "$edge_alive" = 0 ] && [ "$cloud_alive" = 0 ] && { log "neither instance exists; stopping"; exit 1; }
[ "$edge_alive" = 0 ] || sshx edge true || { log "cannot ssh to the 3060; stopping (nothing destroyed)"; exit 1; }
[ "$cloud_alive" = 0 ] || sshx cloud true || { log "cannot ssh to the A6000; stopping (nothing destroyed)"; exit 1; }
log "watching 3060 $EDGE_ID ($est) and A6000 $CLOUD_ID ($cst) | credit \$$credit | together \$$price/h"
log "check: the credit above must equal the balance in the Vast console"
# keep a record of both machines (Vast forgets a destroyed instance): the full record, with
# addresses, in vast_logs/ (not committed); a record without addresses in outputs/
mkdir -p vast_logs
"$VASTAI" show instances --raw > "vast_logs/instances_$(date +%Y%m%d_%H%M).json" 2>/dev/null
"$VASTAI" show instances --raw 2>/dev/null | python3 -c '
import csv, json, sys, time
d = json.load(sys.stdin); d = d.get("instances", d) if isinstance(d, dict) else d
role = {sys.argv[1]: "edge_3060", sys.argv[2]: "cloud_a6000"}
keys = ["instance_id", "role", "machine_id", "host_id", "gpu_name", "num_gpus", "gpu_ram", "cpu_name",
        "cpu_cores_effective", "cpu_ram", "disk_space", "geolocation", "dph_total", "inet_up", "inet_down",
        "inet_up_cost", "inet_down_cost", "driver_version", "cuda_max_good", "image_uuid", "start_date", "recorded"]
f = "outputs/rented_machines_dec12.csv"
import os; new = not os.path.isfile(f)
with open(f, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    if new: w.writeheader()
    for i in d:
        if str(i.get("id")) in role:
            row = {k: i.get(k) for k in keys}
            row.update(instance_id=i.get("id"), role=role[str(i.get("id"))], recorded=time.strftime("%F %T"))
            w.writerow(row)
            print("%s: instance %s, machine %s, host %s, %s, %s, $%s/h" % (row["role"], row["instance_id"], row["machine_id"], row["host_id"], row["gpu_name"], row["geolocation"], row["dph_total"]))
' "$EDGE_ID" "$CLOUD_ID" | while read -r line; do log "$line"; done
log "destroy below \$$MIN_CREDIT or ${RESERVE_H} h of credit; copy every ${SYNC_MIN} min (${FAST_SYNC_MIN} min when low); max ${MAX_HOURS} h"
edge_hold=0; cloud_hold=0
start=$(date +%s); last_sync=0; last_stall_note=0; noted_edge_stop=0; noted_cloud_stop=0
idle_edge=0; idle_cloud=0
while true; do
  now=$(date +%s)
  if state=$(credit_state); then
    read -r credit price est cst <<< "$state"
    [ "$est" = gone ] && [ "$edge_alive" = 1 ] && { log "3060 is gone (destroyed outside this watcher?)"; edge_alive=0; }
    [ "$cst" = gone ] && [ "$cloud_alive" = 1 ] && { log "A6000 is gone (destroyed outside this watcher?)"; cloud_alive=0; }
    [ "$edge_alive" = 0 ] && [ "$cloud_alive" = 0 ] && { log "no machine left; stopping"; exit 0; }
    if python3 -c "import sys; c,p,m,r=map(float,sys.argv[1:]); sys.exit(0 if c < max(m, p*r) else 1)" \
         "$credit" "$price" "$MIN_CREDIT" "$RESERVE_H"; then
      hurry_and_destroy "credit low (\$$credit at \$$price/h)"
    fi
    low=$(python3 -c "import sys; c,p,m,r=map(float,sys.argv[1:]); print(1 if c < max(m, p*r) + 1.5*p else 0)" \
          "$credit" "$price" "$MIN_CREDIT" "$RESERVE_H")
  else
    log "could not read the credit this minute"; low=1
  fi
  [ $((now - start)) -ge $((MAX_HOURS * 3600)) ] && hurry_and_destroy "reached ${MAX_HOURS} h"

  # finished?
  if [ "$edge_alive" = 1 ] && [ "$edge_hold" = 0 ]; then
    if sshx edge "grep -q 'ALL RUNS FINISHED' $REMOTE/r1r5_edge.log" 2>/dev/null; then
      edge_finished
    elif [ "$noted_edge_stop" = 0 ] && sshx edge "grep -q 'RUNS STOPPED WITH MISSING ANSWERS' $REMOTE/r1r5_edge.log" 2>/dev/null; then
      sync_machine edge; log "3060 STOPPED WITH MISSING ANSWERS: results copied, 3060 KEPT (continue the run there)"
      noted_edge_stop=1
    fi
  fi
  if [ "$cloud_alive" = 1 ] && [ "$cloud_hold" = 0 ]; then
    if sshx cloud "grep -q 'A6000 QUEUE FINISHED' $REMOTE/cloud_queue.log" 2>/dev/null; then
      cloud_finished
    elif [ "$noted_cloud_stop" = 0 ] && sshx cloud "grep -q 'A6000 QUEUE STOPPED WITH PROBLEMS' $REMOTE/cloud_queue.log" 2>/dev/null; then
      sync_machine cloud; log "A6000 STOPPED WITH PROBLEMS: results copied, A6000 KEPT"; noted_cloud_stop=1
    fi
  fi

  # still working? (a job process must be running unless finished)
  if [ "$edge_alive" = 1 ]; then
    if sshx edge "pgrep -f 'run_r1r5.sh|exp26_controller_traces' > /dev/null" 2>/dev/null; then idle_edge=0
    else idle_edge=$((idle_edge + 1)); fi
  fi
  if [ "$cloud_alive" = 1 ]; then
    if sshx cloud "pgrep -f 'run_cloud_queue.sh' > /dev/null" 2>/dev/null; then idle_cloud=0
    else idle_cloud=$((idle_cloud + 1)); fi
  fi
  if [ $((now - last_stall_note)) -ge 1800 ]; then
    [ "$edge_alive" = 1 ] && [ "$idle_edge" -ge "$STALL_MIN" ] && \
      log "STALLED: no run on the 3060 for ${idle_edge} min and not finished (kept; \$$price/h for both)"
    [ "$cloud_alive" = 1 ] && [ "$idle_cloud" -ge "$STALL_MIN" ] && \
      log "STALLED: no queue on the A6000 for ${idle_cloud} min and not finished (kept)"
    last_stall_note=$now
  fi

  # regular copies
  every=$SYNC_MIN; [ "${low:-0}" = 1 ] && every=$FAST_SYNC_MIN
  if [ $((now - last_sync)) -ge $((every * 60)) ]; then
    msg=""
    if [ "$edge_alive" = 1 ]; then
      sync_machine edge && msg="3060 copied" || msg="3060 copy incomplete"
      n=$("$PY" -c "import glob,pandas as pd; print(sum(len(pd.read_csv(f)) for f in glob.glob('outputs/exp26_traces_r1_3060_k*/runs.csv') + glob.glob('outputs/exp26_traces_r5_3060/runs.csv') if 'smoke' not in f))" 2>/dev/null)
      msg="$msg (${n:-0}/370 answers)"
    fi
    if [ "$cloud_alive" = 1 ]; then
      sync_machine cloud && msg="$msg; A6000 copied" || msg="$msg; A6000 copy incomplete"
    fi
    log "$msg | credit \$${credit:-?}, \$${price:-?}/h"
    last_sync=$now
  fi
  sleep "$LOOP_S"
done
