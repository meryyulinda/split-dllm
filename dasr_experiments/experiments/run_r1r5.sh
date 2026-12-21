#!/usr/bin/env bash
# R1 and R5 (December 2026; RUNS_DEC12.md), run from dasr_experiments/ on an EDGE:
#   the RTX 3060 (WHO=3060, R1 + R5), or the reference A6000 (WHO=a6000_ref, R1 only).
# The two DASR clouds listen on 127.0.0.1:7000 (split 4) and 127.0.0.1:7002 (split 20): on the
# cloud machine itself, or on the 3060 through experiments/tunnel_to_cloud.sh.
#
#   R1  edge factor: bf16, no relay ("direct"), 10 GSM8K questions, both backends, split 4
#       and split 20 (one backend at a time at split 20, so the 3060's 12 GB suffice)
#   R5  Table 5: the codec controller on uplink traces step_100_10, phone_lte_lab,
#       tmobile_lte_up, 10 questions, Fast-dLLM (6 policies) and dLLM-Cache (5 policies)
#
# Recorded besides the answers (exp26_controller_traces.py: edge/cloud/network time, steps,
# bytes, codec per step, round trip, edge energy from NVML and above idle, idle power):
#   outputs/env_<who>.txt            the machine (GPU, driver, power limit, clocks, CPU, packages)
#   outputs/gpu_monitor_<who>.csv    power, clocks, temperature, use every 5 s during the runs
#   outputs/link_probe_<who>.csv     round trip, uplink and downlink between the machines, measured
#                                    before R1, between R1 and R5 and after R5 (set CLOUD_ADDR and
#                                    CLOUD_SSH_PORT, as for the tunnel)
#   outputs/edge_power_limit_<who>.txt
#
#   SMOKE=1 bash experiments/run_r1r5.sh > r1r5_smoke.log 2>&1        # 1 question; ~35 min
#   nohup bash experiments/run_r1r5.sh > r1r5_edge.log 2>&1 &            # 3060: ~9 h
#   WHO=a6000_ref PARTS=r1 bash experiments/run_r1r5.sh                  # done by run_cloud_queue.sh
# GUARD=127.0.0.1:7001 pauses for other jobs on shared lab GPUs (gpu_guard.py); the rented
# machines are not shared, so the default is GUARD=none. A part that stops (e.g. a dropped
# tunnel or a cloud restarting) is retried every 2 min for up to 80 min; finished answers are
# kept. Ends with a completeness check (check_r1r5.py: CHECK PASSED / FAILED) and, unless SMOKE,
# "ALL RUNS FINISHED" (only after a passing check) or "RUNS STOPPED WITH MISSING ANSWERS".
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
WHO="${WHO:-3060}"
PARTS="${PARTS:-r1 r5}"
GUARD="${GUARD:-none}"
CLOUD4="${CLOUD4:-127.0.0.1:7000}"
CLOUD20="${CLOUD20:-127.0.0.1:7002}"
SMOKE="${SMOKE:-0}"
RETRIES="${RETRIES:-40}"
log() { echo "$(date '+%F %T') $*"; }
if [ "$SMOKE" = "1" ]; then
  N=1; SFX="_smoke"; R5_TRACES="step_100_10"; SMOKE_ARG=(--smoke)
else
  N=10; SFX=""; R5_TRACES="step_100_10,phone_lte_lab,tmobile_lte_up"; SMOKE_ARG=()
fi
if [ "$GUARD" = "none" ]; then GUARD_ARG=(--guard ""); GUARDED_ARG=(); else GUARD_ARG=(--guard "$GUARD"); GUARDED_ARG=(--guarded); fi
mkdir -p outputs

log "=== preflight (edge $WHO, parts: $PARTS, guard: $GUARD)"
bash experiments/describe_machine.sh "$WHO" > "outputs/env_${WHO}${SFX}.txt" 2>&1
python - "$GUARD" "$CLOUD4" "$CLOUD20" "outputs/edge_power_limit_${WHO}.txt" <<'PY' || { log "PREFLIGHT FAILED"; exit 1; }
import os, socket, subprocess, sys
import accelerate, pynvml, torch, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| accelerate", accelerate.__version__)
for repo in ("../../dLLM-cache-official", "../../Fast-dLLM"):
    print(repo, subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True,
                               text=True).stdout.strip())
from huggingface_hub import constants
ref = __import__("pathlib").Path(constants.HF_HUB_CACHE, "models--Dream-org--Dream-v0-Instruct-7B", "refs", "main")
print("Dream snapshot", ref.read_text().strip() if ref.is_file() else "?")
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]))
limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3
open(sys.argv[4], "w").write(f"{limit:.1f} W enforced power limit\n")
print("edge GPU", torch.cuda.get_device_name(0), "| power limit", f"{limit:.0f} W",
      "| energy counter", pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1e3, "J")
names, addrs = ("guard", "cloud split 4", "cloud split 20"), sys.argv[1:4]
for name, addr in zip(names, addrs):
    if addr == "none":
        continue
    host, port = addr.rsplit(":", 1)
    socket.create_connection((host, int(port)), timeout=10).close()
    print(f"{name} reachable at {addr}")
PY
[ "$GUARD" = "none" ] || python experiments/gpu_guard.py status --addr "$GUARD"

bash experiments/gpu_monitor.sh "outputs/gpu_monitor_${WHO}${SFX}.csv" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

probe() {  # $1 = label; only when the cloud's ssh address is known (the 3060)
  [ -n "${CLOUD_ADDR:-}" ] && [ -n "${CLOUD_SSH_PORT:-}" ] || return 0
  python experiments/link_probe.py --label "$1$SFX" --who "$WHO" --cloud "$CLOUD4" \
    --ssh-addr "$CLOUD_ADDR" --ssh-port "$CLOUD_SSH_PORT" || log "link probe $1 failed (runs continue)"
}

drive() {  # $1 = label, rest = arguments of exp26_controller_traces.py
  local label="$1"; shift
  for attempt in $(seq 1 "$RETRIES"); do
    log "=== $label (attempt $attempt)"
    if python experiments/exp26_controller_traces.py ${GUARD_ARG[@]+"${GUARD_ARG[@]}"} "$@"; then return 0; fi
    log "$label stopped; retrying in 120 s (finished answers are kept)"
    sleep 120
  done
  log "$label FAILED $RETRIES times"
}

probe before_r1
if [[ " $PARTS " == *" r1 "* ]]; then
  drive "R1 split 4, both backends" --cloud "$CLOUD4" --split 4 --tag "r1_${WHO}_k4${SFX}" \
    --traces direct --dllm-traces direct --fastdllm-policies bf16 --dllm-policies bf16 --n "$N" --dllm-n "$N"
  drive "R1 split 20, Fast-dLLM" --cloud "$CLOUD20" --split 20 --tag "r1_${WHO}_k20_fast${SFX}" \
    --traces direct --dllm-traces "" --fastdllm-policies bf16 --dllm-policies "" --n "$N"
  drive "R1 split 20, dLLM-Cache" --cloud "$CLOUD20" --split 20 --tag "r1_${WHO}_k20_dllm${SFX}" \
    --traces "" --dllm-traces direct --fastdllm-policies "" --dllm-policies bf16 --dllm-n "$N"
  probe after_r1
fi
if [[ " $PARTS " == *" r5 "* ]]; then
  drive "R5 Table 5" --cloud "$CLOUD4" --split 4 --tag "r5_${WHO}${SFX}" \
    --traces "$R5_TRACES" --dllm-traces "$R5_TRACES" \
    --fastdllm-policies bf16,int8,int4,auto,auto_int4,auto_int4_gamma \
    --dllm-policies bf16,int8,int4,auto,auto_int4 --n "$N" --dllm-n "$N"
  probe after_r5
fi

log "=== completeness check"
if python experiments/check_r1r5.py --who "$WHO" --parts "$PARTS" ${SMOKE_ARG[@]+"${SMOKE_ARG[@]}"} ${GUARDED_ARG[@]+"${GUARDED_ARG[@]}"} \
     --traces "$R5_TRACES"; then
  log "CHECK PASSED"; check_ok=1
else
  log "CHECK FAILED: see the lines above"; check_ok=0
fi
# The watcher destroys the instance on "ALL RUNS FINISHED" only; after a failed check it keeps it.
if [ "$SMOKE" != "1" ]; then
  if [ "$check_ok" = "1" ]; then log "ALL RUNS FINISHED"; else log "RUNS STOPPED WITH MISSING ANSWERS"; fi
fi
