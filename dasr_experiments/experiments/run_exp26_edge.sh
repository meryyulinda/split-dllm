#!/usr/bin/env bash
# Exp26 edge side (the rented RTX 3060, from ~/work/split-dllm/dasr_experiments, after setup_exp26_edge.sh
# and with the reverse tunnel from the lab open, so the cloud is at 127.0.0.1:7000 here):
#   SMOKE=1 nohup bash experiments/run_exp26_edge.sh > exp26_edge_smoke.log 2>&1 &   # ~20-30 min
#   nohup bash experiments/run_exp26_edge.sh > exp26_edge.log 2>&1 &                 # ~4-5 h
# Part A  framework check (experiments/dasr_smoke.py) across the two machines: backend
#         selector, bf16 answers vs the single-process runs (information: another GPU type),
#         plain INT8/INT4 bytes, the controller on the direct path and on a 10 Mbit/s / 20 ms
#         relay (INT8; INT4 when allowed), gamma opt-in, 3 users at once.
# Part B  experiments/exp26_controller_traces.py: the controller on the four uplink traces.
# Ends with "EXP26 ALL DONE". Re-running resumes Part B (Part A is short and reruns).
#   CLOUD=127.0.0.1:7000  TAG=vast_3060  PART=AB (A, B or AB)
set -uo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
CLOUD="${CLOUD:-127.0.0.1:7000}"
TAG="${TAG:-vast_3060}"
PART="${PART:-AB}"
SMOKE="${SMOKE:-0}"
log() { echo "$(date '+%F %T') $*"; }

python - "$CLOUD" <<'PY' || { log "cannot reach the cloud at $CLOUD: is the tunnel open and the server listening?"; exit 1; }
import socket, sys
h, p = sys.argv[1].rsplit(":", 1)
socket.create_connection((h, int(p)), timeout=10).close()
PY
log "cloud reachable at $CLOUD; edge GPU $(nvidia-smi --query-gpu=name --format=csv,noheader)"

if [[ "$PART" == *A* ]]; then
  N=2; STAG="exp26_${TAG}"
  if [ "$SMOKE" = "1" ]; then N=1; STAG="${STAG}_smoke"; fi
  python -m src.net_relay --duplex --listen 127.0.0.1:7001 --target "$CLOUD" --mbps 10 --delay-ms 10 \
    > exp26_relay_slow.log 2>&1 &
  RELAY=$!
  sleep 2
  log "Part A: framework check (n=$N)"
  python experiments/dasr_smoke.py --direct "$CLOUD" --slow 127.0.0.1:7001 --n "$N" --tag "$STAG" --cross-gpu
  kill $RELAY 2>/dev/null
  log "Part A done: outputs/dasr_smoke_${STAG}/report.json"
fi

if [[ "$PART" == *B* ]]; then
  log "Part B: controller on uplink traces"
  if [ "$SMOKE" = "1" ]; then
    python experiments/exp26_controller_traces.py --cloud "$CLOUD" --tag "$TAG" --smoke
  else
    python experiments/exp26_controller_traces.py --cloud "$CLOUD" --tag "$TAG"
  fi
  log "Part B done"
fi
log "EXP26 ALL DONE"
