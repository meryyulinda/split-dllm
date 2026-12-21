#!/usr/bin/env bash
# Prints everything about this machine that can affect timing or energy (no IP addresses):
#   bash experiments/describe_machine.sh <name> > outputs/env_<name>.txt     (from dasr_experiments/)
echo "machine: ${1:-?}   time: $(date '+%F %T %Z')"
echo "== GPU"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.width.current,temperature.gpu --format=csv 2>&1
nvidia-smi -q -d PERFORMANCE,POWER,CLOCK 2>&1 | sed -n 1,80p
echo "== CUDA / Python packages"
python -c "import sys, torch, transformers, accelerate; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version()); print('transformers', transformers.__version__, 'accelerate', accelerate.__version__)" 2>&1
pip freeze 2>/dev/null | grep -iE "^(torch|transformers|accelerate|safetensors|huggingface|numpy|pandas|nvidia-ml-py|sentencepiece)"
echo "== repos"
for r in . ../../dLLM-cache-official ../../Fast-dLLM; do echo "$r $(git -C "$r" rev-parse HEAD 2>/dev/null)"; done
python -c "from huggingface_hub import constants; import pathlib; p=pathlib.Path(constants.HF_HUB_CACHE,'models--Dream-org--Dream-v0-Instruct-7B','refs','main'); print('Dream snapshot', p.read_text().strip() if p.is_file() else '?')" 2>&1
echo "== CPU / memory / disk"
lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|MHz"
free -g | head -2
df -h ~ | tail -1
echo "== OS"
uname -srm; cat /etc/os-release 2>/dev/null | grep PRETTY
