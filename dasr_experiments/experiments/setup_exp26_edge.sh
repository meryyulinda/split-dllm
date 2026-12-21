#!/usr/bin/env bash
# One-time setup of the rented edge machine (vast.ai, one RTX 3060 12 GB, PyTorch 2.5 image)
# for Exp26 (the final DASR framework on a real edge). Run in its home directory:
#   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_exp26_edge.sh
#   bash setup_exp26_edge.sh
# Disk: about 25 GB (code + the checkpoint shards that hold Dream's embedding and layers 1..4).
set -euo pipefail
mkdir -p ~/work && cd ~/work
[ -d split-dllm ] || git clone --depth 1 https://github.com/meryyulinda/split-dllm.git
[ -d dLLM-cache-official ] || git clone --depth 1 https://github.com/maomaocun/dLLM-cache.git dLLM-cache-official
[ -d Fast-dLLM ] || git clone --depth 1 https://github.com/NVlabs/Fast-dLLM.git
pip install -q "transformers==4.46.2" accelerate sentencepiece pandas safetensors huggingface_hub \
  pyarrow nvidia-ml-py
cd split-dllm/dasr_experiments
# load both edge halves once (downloads only the shards they need) and check the GPU
python - <<'PY'
import sys, torch
sys.path.insert(0, "..")                       # split-dllm/ (dasr_framework)
from dasr_framework.edge import DASREdge
e = DASREdge("127.0.0.1:1", split=4)          # loads; does not connect
print("edge halves loaded on", torch.cuda.get_device_name(0),
      f"{torch.cuda.memory_allocated(0) / 2**30:.1f} GiB")
PY
python -c "import sys; sys.path.insert(0, 'experiments'); from exp10d_gsm8k_refresh import load_cases; print(len(load_cases(n=10, start=0)), 'GSM8K questions ready')"
python -c "import pynvml; pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0); print('NVML power', pynvml.nvmlDeviceGetPowerUsage(h) / 1e3, 'W')"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv,noheader
df -h ~ | tail -1
echo "setup done: cd ~/work/split-dllm/dasr_experiments"
