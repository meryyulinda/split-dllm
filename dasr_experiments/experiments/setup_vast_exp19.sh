#!/usr/bin/env bash
# One-time setup of a rented 2x RTX A6000 machine (vast.ai, PyTorch 2.5 image) for the clean
# rerun of Exp19 (plain INT8 / INT4 rows) with run_vast_exp19.sh. Disk: about 60 GB.
# Run in the home directory of the rented machine:
#   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_vast_exp19.sh
#   bash setup_vast_exp19.sh 2>&1 | tee setup.log
set -euo pipefail
mkdir -p ~/work && cd ~/work
[ -d split-dllm ] || git clone --depth 1 https://github.com/meryyulinda/split-dllm.git
# the paths the configs expect, relative to dasr_experiments/: ../../dLLM-cache-official and ../../Fast-dLLM
[ -d dLLM-cache-official ] || git clone --depth 1 https://github.com/maomaocun/dLLM-cache.git dLLM-cache-official
[ -d Fast-dLLM ] || git clone --depth 1 https://github.com/NVlabs/Fast-dLLM.git Fast-dLLM
# same library versions as the lab runs (torch 2.5.1, transformers 4.46.2). Images with a newer
# torch get torch 2.5.1 (CUDA 12.4 build, needs Python <= 3.12), and the pin file keeps later pip
# installs (e.g. a new accelerate) from upgrading it again.
printf 'torch==2.5.1\ntorchvision==0.20.1\ntorchaudio==2.5.1\n' > ~/torch_pin.txt
if ! python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.5.1') else 1)" 2>/dev/null; then
  python -c "import sys; assert sys.version_info < (3, 13), f'torch 2.5.1 needs Python <= 3.12, this image has {sys.version.split()[0]}; rent with the PyTorch 2.5 template'"
  pip install -q torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
fi
pip install -q -c ~/torch_pin.txt "transformers==4.46.2" accelerate sentencepiece pandas safetensors huggingface_hub
python -c "import torch; print('torch', torch.__version__, 'GPUs', torch.cuda.device_count())"
python - <<'PY'
import torch, transformers
assert torch.__version__.startswith("2.5.1"), f"expected torch 2.5.1, got {torch.__version__}"
assert transformers.__version__ == "4.46.2", transformers.__version__
assert torch.cuda.device_count() >= 2, "needs 2 GPUs"
print("versions ok:", torch.__version__, transformers.__version__)
PY
# weights, so the timed runs do not wait on downloads
python -c "from huggingface_hub import snapshot_download as s; s('Dream-org/Dream-v0-Instruct-7B'); s('GSAI-ML/LLaDA-8B-Instruct')"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,power.limit,clocks.max.sm --format=csv
df -h ~ | tail -1
echo "setup done: cd ~/work/split-dllm/dasr_experiments, then start run_vast_exp19.sh (SMOKE=1 first)"
