#!/usr/bin/env bash
# Two separate Python environments for Exp24 (Nemotron-Labs-Diffusion-8B) and Exp25
# (LLaDA2.0-mini), so the transformers version that Dream and LLaDA use stays untouched.
#   Nemotron:      transformers 5.0.0 (its config.json: "transformers_version": "5.0.0";
#                  the model card requires transformers>=5.0)
#   LLaDA2.0-mini: transformers 4.57.1 (its config.json)
# Both reuse the torch of the Python you run this with (--system-site-packages); the
# models' code needs torch >= 2.5 (Nemotron imports torch.nn.attention.flex_attention).
# Run once, from dasr_experiments/, with the Python of your usual environment active:
#   bash envs/setup_blockcausal_envs.sh
# Then download the two models (weights only, about 17 GB and 33 GB) at the pinned revisions:
#   ~/venvs/dasr-nemotron/bin/python -c "from huggingface_hub import snapshot_download as s; s('nvidia/Nemotron-Labs-Diffusion-8B', revision='16c67f0560b912e93e0cabb6e0c4f5c3086d95fc')"
#   ~/venvs/dasr-llada2/bin/python   -c "from huggingface_hub import snapshot_download as s; s('inclusionAI/LLaDA2.0-mini', revision='dad945cac317da394b390f82c7b40691d8a881ed')"
# (run_exp24.sh / run_exp25.sh also download them if missing.)
set -euo pipefail
BASE_PY="${BASE_PY:-$(command -v python)}"
"$BASE_PY" -c "import torch; v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); assert v>=(2,5), torch.__version__; print('torch', torch.__version__)"
mkdir -p "$HOME/venvs"
make_env() {  # $1 = name, $2 = requirements file
  local env="$HOME/venvs/$1"
  if [ ! -x "$env/bin/python" ]; then
    "$BASE_PY" -m venv --system-site-packages "$env"
  fi
  "$env/bin/python" -m pip install --upgrade pip
  "$env/bin/python" -m pip install -r "$2"
  "$env/bin/python" -c "import torch, transformers; print('$1:', 'torch', torch.__version__, 'transformers', transformers.__version__)"
}
make_env dasr-nemotron envs/requirements_nemotron.txt
make_env dasr-llada2 envs/requirements_llada2.txt
