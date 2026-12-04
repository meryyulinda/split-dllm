#!/usr/bin/env bash
# One-time setup of a rented 2x RTX A6000 machine (vast.ai, PyTorch 2.5 image, >= 150 GB disk)
# for Exp24 (Nemotron), Exp25 (LLaDA2.0-mini) and Exp10E (Dream, prompt-tail check on HotpotQA).
# Run in the home directory of the rented machine:
#   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr1/experiments/setup_vast_blockcausal.sh
#   bash setup_vast_blockcausal.sh
# Then start everything (it runs on its own; you can log out):
#   cd ~/work/split-dllm/dasr1 && nohup bash experiments/run_vast_blockcausal.sh > vast_all.log 2>&1 &
set -euo pipefail
mkdir -p ~/work && cd ~/work
[ -d split-dllm ] || git clone --depth 1 https://github.com/meryyulinda/split-dllm.git
[ -d dLLM-cache-official ] || git clone --depth 1 https://github.com/maomaocun/dLLM-cache.git dLLM-cache-official
python -c "import torch; print('torch', torch.__version__, 'GPUs', torch.cuda.device_count())"
# base environment: Dream and the official dLLM-Cache code (Exp10E), as on the lab server
pip install -q "transformers==4.46.2" accelerate sentencepiece pandas safetensors huggingface_hub pyarrow
cd split-dllm/dasr1
# two separate environments for the block-causal models (reuse the base torch)
bash envs/setup_blockcausal_envs.sh
# data and weights (pinned revisions), so the runs do not wait on downloads
[ -s data/hotpotqa/dev_distractor_first100.jsonl ] || \
  python -c "from src.hotpotqa import prepare_from_hub; print(prepare_from_hub('data/hotpotqa/dev_distractor_first100.jsonl', 100), 'questions kept')"
python -c "from huggingface_hub import snapshot_download as s; s('Dream-org/Dream-v0-Instruct-7B')"
~/venvs/dasr-nemotron/bin/python -c "from huggingface_hub import snapshot_download as s; s('nvidia/Nemotron-Labs-Diffusion-8B', revision='16c67f0560b912e93e0cabb6e0c4f5c3086d95fc')"
~/venvs/dasr-llada2/bin/python -c "from huggingface_hub import snapshot_download as s; s('inclusionAI/LLaDA2.0-mini', revision='dad945cac317da394b390f82c7b40691d8a881ed')"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
df -h ~ | tail -1
echo "setup done: cd ~/work/split-dllm/dasr1 && nohup bash experiments/run_vast_blockcausal.sh > vast_all.log 2>&1 &"
