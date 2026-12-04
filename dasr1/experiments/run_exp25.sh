#!/usr/bin/env bash
# Exp25: LLaDA2.0-mini (16B MoE), rows sent without a cache, with the exact prefix cache, and by DASR's row rule.
# Once: bash envs/setup_blockcausal_envs.sh
#   nohup bash experiments/run_exp25.sh > exp25.log 2>&1 &
#   default GPUS=2,1 (cloud GPU 2, edge GPU 1), the reverse of run_exp24.sh, so both fit at once; N=100 for more answers; SKIP_WAIT=1 to start at once
#   LLADA2_SAMPLER=greedy for an argmax check (the released sampler draws at random even at temperature 0)
# Can run at the same time as run_exp24.sh. See EXP24_25_NOTES.md.
GPUS="${GPUS:-2,1}" MODEL=llada2 exec bash "$(dirname "$0")/run_blockcausal_rows.sh"
