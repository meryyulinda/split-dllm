#!/usr/bin/env bash
# Exp24: Nemotron-Labs-Diffusion-8B, rows sent by the native cache-aware split vs DASR's row rule.
# Once: bash envs/setup_blockcausal_envs.sh
#   nohup bash experiments/run_exp24.sh > exp24.log 2>&1 &
#   default GPUS=1,2 (cloud GPU 1, edge GPU 2); N=100 for more answers; SKIP_WAIT=1 to start at once
# Can run at the same time as run_exp25.sh. See EXP24_25_NOTES.md.
MODEL=nemotron exec bash "$(dirname "$0")/run_blockcausal_rows.sh"
