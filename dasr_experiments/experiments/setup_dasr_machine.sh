#!/usr/bin/env bash
# One-time setup of a rented machine for the December 2026 runs (RUNS_DEC12.md), identical on
# both machines and to the lab: Python 3.10, torch 2.5.1+cu124, transformers 4.46.2,
# accelerate 1.15.0, dLLM-Cache 17235bf, Fast-dLLM a9b81e4, Dream snapshot 05334cb, loaded
# offline afterwards so nothing updates itself.
#   ROLE=edge   the RTX 3060 (12 GB): checks that every edge half of R1 / R5 fits
#   ROLE=cloud  the RTX A6000 (48 GB): checks that the clouds, the reference edge, Exp22 and the
#               L1 check can load
# Run in the home directory of the rented machine (vast.ai, PyTorch template):
#   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_dasr_machine.sh
#   ROLE=edge bash setup_dasr_machine.sh 2>&1 | tee setup.log        (or ROLE=cloud)
# Disk: about 40 GB. Afterwards every run starts with:  source ~/dasr_env.sh
# The machine's description (GPU, driver, power limit, clocks, CPU, memory, packages, commits)
# goes to ~/work/split-dllm/dasr_experiments/outputs/env_<ROLE>.txt.
set -euo pipefail
ROLE="${ROLE:?set ROLE=edge or ROLE=cloud}"
case "$ROLE" in edge|cloud) ;; *) echo "ROLE must be edge or cloud"; exit 1;; esac
DLLM_CACHE_COMMIT=17235bffc8c5b587a2dc6f7dc76fcd01eab76e3a
FASTDLLM_COMMIT=a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b
DREAM_REVISION=05334cb9faaf763692dcf9d8737c642be2b2a6ae
mkdir -p ~/work && cd ~/work
[ -d split-dllm ] || git clone --depth 1 https://github.com/meryyulinda/split-dllm.git
[ -d dLLM-cache-official ] || git clone https://github.com/maomaocun/dLLM-cache.git dLLM-cache-official
[ -d Fast-dLLM ] || git clone https://github.com/NVlabs/Fast-dLLM.git
git -C dLLM-cache-official checkout -q "$DLLM_CACHE_COMMIT"
git -C Fast-dLLM checkout -q "$FASTDLLM_COMMIT"
# Python 3.10 as on the lab (a uv-managed venv if the image has another version)
if python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)"; then
  PIP=(pip install -q)
  echo 'export HF_HUB_OFFLINE=1' > ~/dasr_env.sh
else
  pip install -q uv
  uv python install 3.10
  [ -d ~/py310 ] || uv venv ~/py310 --python 3.10
  source ~/py310/bin/activate
  PIP=(uv pip install -q)
  printf 'source ~/py310/bin/activate\nexport HF_HUB_OFFLINE=1\n' > ~/dasr_env.sh
fi
python -c "import sys; print('python', sys.version.split()[0])"
# torch 2.5.1 (CUDA 12.4 build) pinned, so that later installs cannot upgrade it
printf 'torch==2.5.1\ntorchvision==0.20.1\ntorchaudio==2.5.1\n' > ~/torch_pin.txt
if ! python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.5.1') else 1)" 2>/dev/null; then
  "${PIP[@]}" torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
fi
"${PIP[@]}" -c ~/torch_pin.txt "transformers==4.46.2" "accelerate==1.15.0" sentencepiece pandas \
  safetensors huggingface_hub pyarrow nvidia-ml-py
# the lab's Dream snapshot, and refs/main pointing at it, for offline loading
python - "$DREAM_REVISION" <<'PY'
import os, sys
from huggingface_hub import constants, snapshot_download
rev = sys.argv[1]
path = snapshot_download("Dream-org/Dream-v0-Instruct-7B", revision=rev)
refs = os.path.join(constants.HF_HUB_CACHE, "models--Dream-org--Dream-v0-Instruct-7B", "refs")
os.makedirs(refs, exist_ok=True)
open(os.path.join(refs, "main"), "w").write(rev)
print("Dream snapshot", rev, "at", path)
PY
export HF_HUB_OFFLINE=1
cd split-dllm/dasr_experiments
python - <<'PY'
import sys, torch, transformers, accelerate, pynvml
assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__.startswith("2.5.1"), torch.__version__
assert transformers.__version__ == "4.46.2", transformers.__version__
assert accelerate.__version__ == "1.15.0", accelerate.__version__
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
print("versions ok:", torch.__version__, transformers.__version__, "|", torch.cuda.get_device_name(0),
      "| energy counter", pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1e3, "J")
PY
if [ "$ROLE" = "edge" ]; then
  # load every edge half the runs need, one at a time (checks the 12 GB)
  specs=("4 fastdllm,dllm_cache" "20 fastdllm" "20 dllm_cache")
else
  # the reference edge runs next to the two clouds on the same A6000
  specs=("4 fastdllm,dllm_cache" "20 fastdllm,dllm_cache")
fi
for spec in "${specs[@]}"; do
  set -- $spec
  PYTHONPATH=.. python - "$1" "$2" <<'PY'
import sys, torch
sys.path.insert(0, "..")
from dasr_framework.edge import DASREdge
split, backends = int(sys.argv[1]), tuple(sys.argv[2].split(","))
DASREdge("127.0.0.1:1", split=split, backends=backends)      # loads; does not connect
print(f"split {split} {backends}: {torch.cuda.max_memory_allocated(0) / 2**30:.1f} GiB peak on "
      f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)")
PY
done
if [ "$ROLE" = "cloud" ]; then
  python -c "import sys; sys.path.insert(0, 'experiments'); import exp22_cloud, exp22_edge, exp26_controller_traces, r1_factor; import src.net_relay; print('cloud-side programs import')"
fi
python -c "import sys; sys.path.insert(0, 'experiments'); from exp10d_gsm8k_refresh import load_cases; print(len(load_cases(n=10, start=0)), 'GSM8K questions ready')"
nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv,noheader
df -h ~ | tail -1
git -C ~/work/dLLM-cache-official rev-parse --short HEAD; git -C ~/work/Fast-dLLM rev-parse --short HEAD
bash experiments/describe_machine.sh "$ROLE" > "outputs/env_${ROLE}.txt" 2>&1
echo "machine description: outputs/env_${ROLE}.txt"
echo "setup done ($ROLE): source ~/dasr_env.sh; cd ~/work/split-dllm/dasr_experiments"
