#!/usr/bin/env bash
# One-time setup of the rented edge for R1 / R5 (one RTX 3060 12 GB, vast.ai, PyTorch 2.5
# template, Python <= 3.12). Same library versions as the lab (torch 2.5.1, transformers 4.46.2).
# Run in the home directory of the rented machine:
#   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr1/experiments/setup_r1r5_edge.sh
#   bash setup_r1r5_edge.sh 2>&1 | tee setup.log
# Disk: about 35 GB (code, environment and the checkpoint shards of layers 1..20).
set -euo pipefail
mkdir -p ~/work && cd ~/work
[ -d split-dllm ] || git clone --depth 1 https://github.com/meryyulinda/split-dllm.git
[ -d dLLM-cache-official ] || git clone --depth 1 https://github.com/maomaocun/dLLM-cache.git dLLM-cache-official
[ -d Fast-dLLM ] || git clone --depth 1 https://github.com/NVlabs/Fast-dLLM.git
# torch 2.5.1 (CUDA 12.4 build) pinned, so that later installs cannot upgrade it
printf 'torch==2.5.1\ntorchvision==0.20.1\ntorchaudio==2.5.1\n' > ~/torch_pin.txt
if ! python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.5.1') else 1)" 2>/dev/null; then
  python -c "import sys; assert sys.version_info < (3, 13), f'torch 2.5.1 needs Python <= 3.12, this image has {sys.version.split()[0]}; rent with the PyTorch 2.5 template'"
  pip install -q torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
fi
pip install -q -c ~/torch_pin.txt "transformers==4.46.2" accelerate sentencepiece pandas safetensors \
  huggingface_hub pyarrow nvidia-ml-py
cd split-dllm/dasr1
python - <<'PY'
import torch, transformers, pynvml
assert torch.__version__.startswith("2.5.1"), torch.__version__
assert transformers.__version__ == "4.46.2", transformers.__version__
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
print("versions ok:", torch.__version__, transformers.__version__, "|", torch.cuda.get_device_name(0),
      "| energy counter", pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1e3, "J")
PY
# load every edge half the runs need, one at a time (downloads their shards; checks the 12 GB)
for spec in "4 fastdllm,dllm_cache" "20 fastdllm" "20 dllm_cache"; do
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
python -c "import sys; sys.path.insert(0, 'experiments'); from exp10d_gsm8k_refresh import load_cases; print(len(load_cases(n=10, start=0)), 'GSM8K questions ready')"
nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv,noheader
df -h ~ | tail -1
echo "setup done: cd ~/work/split-dllm/dasr1"
