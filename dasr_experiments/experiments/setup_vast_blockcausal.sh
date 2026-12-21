#!/usr/bin/env bash
# One-time setup of a rented RTX A6000 machine (1 or 2 GPUs; vast.ai, PyTorch 2.5 image) for
# Exp24 (Nemotron), Exp25 (LLaDA2.0-mini) and Exp10E (Dream, prompt-tail check on HotpotQA).
# RUN_EXP24=0 / RUN_EXP25=0 / RUN_EXP10E=0 skip a run and its download; pass the same flags to
# run_vast_blockcausal.sh. Disk: about 40 GB + 17 GB (Exp24) + 33 GB (Exp25) + 15 GB (Exp10E).
# Run in the home directory of the rented machine, e.g. for a machine that runs only Exp25:
#   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_vast_blockcausal.sh
#   RUN_EXP24=0 RUN_EXP10E=0 bash setup_vast_blockcausal.sh
# Then start it (it runs on its own; you can log out):
#   cd ~/work/split-dllm/dasr_experiments && RUN_EXP24=0 RUN_EXP10E=0 nohup bash experiments/run_vast_blockcausal.sh > vast_all.log 2>&1 &
set -euo pipefail
mkdir -p ~/work && cd ~/work
[ -d split-dllm ] || git clone --depth 1 https://github.com/meryyulinda/split-dllm.git
[ -d dLLM-cache-official ] || git clone --depth 1 https://github.com/maomaocun/dLLM-cache.git dLLM-cache-official
python -c "import torch; print('torch', torch.__version__, 'GPUs', torch.cuda.device_count())"
# base environment: Dream and the official dLLM-Cache code (Exp10E), as on the lab server
pip install -q "transformers==4.46.2" accelerate sentencepiece pandas safetensors huggingface_hub pyarrow
cd split-dllm/dasr_experiments
# two separate environments for the block-causal models (reuse the base torch)
bash envs/setup_blockcausal_envs.sh
# data and weights (pinned revisions), so the runs do not wait on downloads
if [ "${RUN_EXP10E:-1}" = "1" ]; then
  [ -s data/hotpotqa/dev_distractor_first100.jsonl ] || \
    python -c "from src.hotpotqa import prepare_from_hub; print(prepare_from_hub('data/hotpotqa/dev_distractor_first100.jsonl', 100), 'questions kept')"
  python -c "from huggingface_hub import snapshot_download as s; s('Dream-org/Dream-v0-Instruct-7B')"
fi
[ "${RUN_EXP24:-1}" = "1" ] && ~/venvs/dasr-nemotron/bin/python -c "from huggingface_hub import snapshot_download as s; s('nvidia/Nemotron-Labs-Diffusion-8B', revision='16c67f0560b912e93e0cabb6e0c4f5c3086d95fc')"
[ "${RUN_EXP25:-1}" = "1" ] && ~/venvs/dasr-llada2/bin/python -c "from huggingface_hub import snapshot_download as s; s('inclusionAI/LLaDA2.0-mini', revision='dad945cac317da394b390f82c7b40691d8a881ed')"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
df -h ~ | tail -1
echo "setup done: cd ~/work/split-dllm/dasr_experiments, then start run_vast_blockcausal.sh with the same RUN_* flags"
