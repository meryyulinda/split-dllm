#!/usr/bin/env bash
# Exp26 cloud side (lab server, from dasr_experiments/): the DASR cloud server (both backends, split after
# layer 4) on one GPU, after that GPU is idle (checked every 5 min). It listens on
# 127.0.0.1:7000 only; the rented edge reaches it through a reverse SSH tunnel opened FROM the
# lab server (the lab opens no port to the internet):
#   nohup bash experiments/run_exp26_cloud.sh > exp26_cloud.log 2>&1 &
#   GPU=2 ...                the GPU to use (default 1)
#   SPLIT=20 PORT=7002 ...   split layer and port (default 4 and 7000)
#   SKIP_IDLE_CHECK=1 ...    start at once
#   KEEP=1 ...               restart the server whenever it exits or is killed (15 s later)
# then, once it prints "listening", open the tunnel (port/address from Vast's Connect button):
#   nohup ssh -i ~/.ssh/id_ed25519_meryvast -p <PORT> root@<ADDRESS> -N -o ServerAliveInterval=30 \
#     -o ExitOnForwardFailure=yes -R 7000:127.0.0.1:7000 > exp26_tunnel.log 2>&1 &
# Stop afterwards:  pkill -f "dasr_framework.cloud --split 4 --port 7000"; pkill -f "R 7000:127.0.0.1:7000"
set -uo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU="${GPU:-1}"; SPLIT="${SPLIT:-4}"; PORT="${PORT:-7000}"
WAIT_SECONDS="${WAIT_SECONDS:-300}"
if [ "${SKIP_IDLE_CHECK:-0}" != "1" ]; then
  while true; do
    max_util=0
    for _ in 1 2 3 4 5; do
      u=$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
      [ "$u" -gt "$max_util" ] && max_util=$u
      sleep 1
    done
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$max_util" -le 10 ] && [ "$free" -ge 30000 ]; then
      echo "$(date '+%F %T') GPU $GPU idle (${free} MiB free), starting."; break
    fi
    echo "$(date '+%F %T') GPU $GPU busy (${max_util}%, ${free} MiB free); checking again in ${WAIT_SECONDS} s ..."
    sleep "$WAIT_SECONDS"
  done
fi
nvidia-smi pmon -i "$GPU" -s um -d 5 -o T > "gpu_pmon_exp26_k${SPLIT}.log" 2>&1 &
PMON=$!
trap 'kill $PMON 2>/dev/null' EXIT
echo "$(date '+%F %T') starting the DASR cloud server on GPU $GPU (split $SPLIT, port $PORT, 127.0.0.1 only)"
while true; do
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=..${PYTHONPATH:+:$PYTHONPATH} python -m dasr_framework.cloud --split "$SPLIT" --port "$PORT"
  code=$?
  [ "${KEEP:-0}" = "1" ] || exit $code
  echo "$(date '+%F %T') cloud server exited (code $code); restarting in 15 s"
  sleep 15
done
