#!/usr/bin/env bash
# Smoke test of the DASR framework on ONE GPU (cloud server and edge client share it; the
# test checks answers and decisions, not timing). Runs in the background and waits until the
# GPU is idle (checked every 5 min):
#   nohup bash experiments/run_dasr_smoke.sh > dasr_smoke.log 2>&1 &         # ~15-25 min
#   GPU=2 ...                the GPU to use (default 2)
#   SKIP_IDLE_CHECK=1 ...    start at once
#   N=10 TAG=n10 ...         questions and output folder outputs/dasr_smoke_<TAG> (default 2, none)
#   PORT=7100 ...            cloud port (relay on PORT+1); default 7000
# It starts the cloud server (dasr_framework/cloud.py: both backends, split after layer 4, port 7000),
# a slow emulated link to it (src/net_relay.py --duplex: 10 Mbit/s, 20 ms, port 7001), and
# experiments/dasr_smoke.py, then stops them. Result: outputs/dasr_smoke/report.json
set -uo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU="${GPU:-2}"; N="${N:-2}"; TAG="${TAG:-}"; PORT="${PORT:-7000}"; RPORT=$((PORT + 1))
WAIT_SECONDS="${WAIT_SECONDS:-300}"
if [ "${SKIP_IDLE_CHECK:-0}" != "1" ]; then
  while true; do
    max_util=0
    for _ in 1 2 3 4 5; do
      u=$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
      [ "$u" -gt "$max_util" ] && max_util=$u
      sleep 1
    done
    if [ "$max_util" -le 10 ]; then echo "$(date '+%F %T') GPU $GPU idle, starting."; break; fi
    echo "$(date '+%F %T') GPU $GPU busy (${max_util}%); checking again in ${WAIT_SECONDS} s ..."
    sleep "$WAIT_SECONDS"
  done
fi
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=..${PYTHONPATH:+:$PYTHONPATH} python -m dasr_framework.cloud --split 4 --port "$PORT" > dasr_cloud_smoke.log 2>&1 &
CLOUD=$!
python -m src.net_relay --duplex --listen 127.0.0.1:$RPORT --target 127.0.0.1:$PORT --mbps 10 --delay-ms 10 \
  > dasr_relay_smoke.log 2>&1 &
RELAY=$!
trap 'kill $CLOUD $RELAY 2>/dev/null' EXIT
for _ in $(seq 1 180); do
  grep -q "listening" dasr_cloud_smoke.log && break
  kill -0 $CLOUD 2>/dev/null || { echo "cloud server failed:"; tail -20 dasr_cloud_smoke.log; exit 1; }
  sleep 10
done
grep -q "listening" dasr_cloud_smoke.log || { echo "cloud server did not start"; exit 1; }
echo "$(date '+%F %T') $(grep listening dasr_cloud_smoke.log)"
CUDA_VISIBLE_DEVICES=$GPU python experiments/dasr_smoke.py --direct 127.0.0.1:$PORT --slow 127.0.0.1:$RPORT \
  --n "$N" ${TAG:+--tag "$TAG"}
echo "$(date '+%F %T') DASR smoke test done (outputs/dasr_smoke${TAG:+_$TAG}/report.json)"
