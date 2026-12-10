#!/usr/bin/env bash
# R1 and R5 (December 2026; see R1R5_NOTES.md), run from dasr1/ on an EDGE:
#   the rented RTX 3060 (WHO=3060, R1 + R5), or the lab's reference A6000 (WHO=lab_a6000, R1 only).
# The DASR clouds run on the lab (GPU 1): split 4 on 127.0.0.1:7000, split 20 on 127.0.0.1:7002,
# and the lab's GPU guard on 127.0.0.1:7001 (reached from the 3060 through the reverse tunnel).
#
#   R1  edge factor: bf16, no relay ("direct"), 10 GSM8K questions, both backends, split 4
#       and split 20 (one backend at a time at split 20, so the 3060's 12 GB suffice)
#   R5  Table 5: the codec controller on uplink traces step_100_10, phone_lte_lab,
#       tmobile_lte_up, 10 questions, Fast-dLLM (6 policies) and dLLM-Cache (5 policies)
#
#   SMOKE=1 bash experiments/run_r1r5.sh > r1r5_smoke.log 2>&1        # 1 question; ~20 min
#   nohup bash experiments/run_r1r5.sh > r1r5_edge.log 2>&1 &            # 3060: ~8 h + pauses
#   WHO=lab_a6000 PARTS=r1 CUDA_VISIBLE_DEVICES=2 nohup bash experiments/run_r1r5.sh > r1_lab.log 2>&1 &
# Every answer waits while another job computes on the lab GPUs and is run again if one did
# (experiments/gpu_guard.py). A part that stops (e.g. a dropped tunnel) is retried; finished
# answers are kept. Ends with a completeness check (CHECK PASSED / FAILED) and, unless SMOKE,
# "ALL RUNS FINISHED", which the lab's watcher (vast_r1r5_watch.sh) waits for.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
WHO="${WHO:-3060}"
PARTS="${PARTS:-r1 r5}"
GUARD="${GUARD:-127.0.0.1:7001}"
CLOUD4="${CLOUD4:-127.0.0.1:7000}"
CLOUD20="${CLOUD20:-127.0.0.1:7002}"
SMOKE="${SMOKE:-0}"
log() { echo "$(date '+%F %T') $*"; }
if [ "$SMOKE" = "1" ]; then
  N=1; SFX="_smoke"; R5_TRACES="step_100_10"
else
  N=10; SFX=""; R5_TRACES="step_100_10,phone_lte_lab,tmobile_lte_up"
fi

log "=== preflight (edge $WHO)"
python - "$GUARD" "$CLOUD4" "$CLOUD20" <<'PY' || { log "PREFLIGHT FAILED"; exit 1; }
import socket, subprocess, sys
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
h = pynvml.nvmlDeviceGetHandleByIndex(int((__import__("os").environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]))
print("edge GPU", torch.cuda.get_device_name(0), "| torch", torch.__version__,
      "| energy counter", pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1e3, "J")
for name, addr in zip(("guard", "cloud split 4", "cloud split 20"), sys.argv[1:]):
    host, port = addr.rsplit(":", 1)
    socket.create_connection((host, int(port)), timeout=10).close()
    print(f"{name} reachable at {addr}")
PY
python experiments/gpu_guard.py status --addr "$GUARD"

drive() {  # $1 = label, rest = arguments of exp26_controller_traces.py; retried up to 3 times
  local label="$1"; shift
  for attempt in 1 2 3; do
    log "=== $label (attempt $attempt)"
    if python experiments/exp26_controller_traces.py --guard "$GUARD" "$@"; then return 0; fi
    log "$label stopped; retrying in 60 s (finished answers are kept)"
    sleep 60
  done
  log "$label FAILED three times"
}

if [[ " $PARTS " == *" r1 "* ]]; then
  drive "R1 split 4, both backends" --cloud "$CLOUD4" --split 4 --tag "r1_${WHO}_k4${SFX}" \
    --traces direct --dllm-traces direct --fastdllm-policies bf16 --dllm-policies bf16 --n "$N" --dllm-n "$N"
  drive "R1 split 20, Fast-dLLM" --cloud "$CLOUD20" --split 20 --tag "r1_${WHO}_k20_fast${SFX}" \
    --traces direct --dllm-traces "" --fastdllm-policies bf16 --dllm-policies "" --n "$N"
  drive "R1 split 20, dLLM-Cache" --cloud "$CLOUD20" --split 20 --tag "r1_${WHO}_k20_dllm${SFX}" \
    --traces "" --dllm-traces direct --fastdllm-policies "" --dllm-policies bf16 --dllm-n "$N"
fi
if [[ " $PARTS " == *" r5 "* ]]; then
  drive "R5 Table 5" --cloud "$CLOUD4" --split 4 --tag "r5_${WHO}${SFX}" \
    --traces "$R5_TRACES" --dllm-traces "$R5_TRACES" \
    --fastdllm-policies bf16,int8,int4,auto,auto_int4,auto_int4_gamma \
    --dllm-policies bf16,int8,int4,auto,auto_int4 --n "$N" --dllm-n "$N"
fi

log "=== completeness check"
python - "$WHO" "$SFX" "$N" "$PARTS" "$R5_TRACES" <<'PY' && log "CHECK PASSED" || log "CHECK FAILED: see the lines above"
import sys
from pathlib import Path
import pandas as pd
who, sfx, n, parts, r5_traces = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(), sys.argv[5].split(",")
want = {}
if "r1" in parts:
    want[f"r1_{who}_k4{sfx}"] = 2 * n
    want[f"r1_{who}_k20_fast{sfx}"] = n
    want[f"r1_{who}_k20_dllm{sfx}"] = n
if "r5" in parts:
    want[f"r5_{who}{sfx}"] = len(r5_traces) * n * (6 + 5)
import pynvml
pynvml.nvmlInit()
import os
gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0)     # PCI order, as nvidia-smi
limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(pynvml.nvmlDeviceGetHandleByIndex(gpu)) / 1e3
bad = 0
for tag, rows in want.items():
    f = Path("outputs") / f"exp26_traces_{tag}" / "runs.csv"
    if not f.is_file():
        print(f"FAIL {tag}: no runs.csv"); bad += 1; continue
    r = pd.read_csv(f)
    problems = []
    if len(r) != rows:
        problems.append(f"{len(r)}/{rows} answers")
    for c in ("edge_s", "edge_energy_j", "latency_s", "steps", "up_mb", "rtt_ms"):
        if c not in r or r[c].isna().any():
            problems.append(f"{c} missing")
    if "edge_energy_j" in r and "wall_s" in r:
        w = r["edge_energy_j"] / r["wall_s"]
        if (w > limit_w * 1.05).any() or (w < 3).any():
            problems.append(f"edge power {w.min():.0f}-{w.max():.0f} W outside 3-{limit_w:.0f} W")
    if "edge_energy_above_idle_j" not in r or r["edge_energy_above_idle_j"].isna().any() \
            or (r["edge_energy_above_idle_j"] < 0).any():
        problems.append("energy above idle missing or negative (idle power measured wrong)")
    if "guarded" not in r or not r["guarded"].astype(str).str.lower().eq("true").all():
        problems.append("not every answer guarded")
    bf = r[r["policy"] == "bf16"]
    per_step = (bf.groupby("backend")["edge_s"].sum() / bf.groupby("backend")["steps"].sum() * 1e3).round(2)
    bad += bool(problems)
    print(f"{'OK  ' if not problems else 'FAIL'} {tag}: {len(r)} answers, accuracy {r['ok'].mean():.2f}, "
          f"edge ms/step (bf16) {per_step.to_dict()}, energy J/answer {r['edge_energy_j'].mean():.0f} "
          f"(above idle {r['edge_energy_above_idle_j'].mean():.0f}, idle {r['edge_idle_w'].iloc[0] if 'edge_idle_w' in r else float('nan'):.1f} W)"
          + (f" | {'; '.join(problems)}" if problems else ""))
sys.exit(1 if bad else 0)
PY
[ "$SMOKE" = "1" ] || log "ALL RUNS FINISHED"
