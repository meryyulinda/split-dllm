#!/usr/bin/env bash
# On the EDGE (RTX 3060): an SSH tunnel to the cloud machine (RTX A6000), so that the cloud
# programs, which listen on the A6000's 127.0.0.1 only, appear on the 3060's 127.0.0.1:
#   127.0.0.1:7000 -> cloud split 4      127.0.0.1:7002 -> cloud split 20
# It uses a key made only for this (~/.ssh/dasr_tunnel, created on the 3060). The key opens
# nothing but the rented A6000, and both machines are destroyed after the runs.
#   bash experiments/tunnel_to_cloud.sh key          # prints the public key (the lab adds it to the A6000)
#   CLOUD_ADDR=<ip> CLOUD_SSH_PORT=<port> nohup bash experiments/tunnel_to_cloud.sh > tunnel.log 2>&1 &
# Use the A6000's DIRECT ssh address (Vast "Direct ssh connect"), not the sshN.vast.ai proxy,
# so the path is the real Internet path between the two machines. Reopened if it drops.
set -uo pipefail
KEY="$HOME/.ssh/dasr_tunnel"
mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"
[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C "dasr-tunnel-edge" -f "$KEY"
if [ "${1:-}" = "key" ]; then cat "$KEY.pub"; exit 0; fi
: "${CLOUD_ADDR:?set CLOUD_ADDR}" "${CLOUD_SSH_PORT:?set CLOUD_SSH_PORT}"
while true; do
  echo "$(date '+%F %T') opening the tunnel"
  ssh -i "$KEY" -p "$CLOUD_SSH_PORT" -N -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes \
      -L 7000:127.0.0.1:7000 -L 7002:127.0.0.1:7002 "root@$CLOUD_ADDR"
  echo "$(date '+%F %T') tunnel closed (code $?); reopening in 5 s"
  sleep 5
done
