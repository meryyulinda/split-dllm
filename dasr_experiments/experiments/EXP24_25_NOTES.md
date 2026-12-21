# Exp24 and Exp25: DASR's row rule on block-causal dLLMs

Status: code written 2026-12-03; not run yet.

## Question

Does DASR's row selection (send S_t = R_t ∪ L_t, the rows the cloud recomputes or whose
logits it reads) send fewer rows than a split that uses the model's own block cache?
Expected answer from the models' code: no. Both models are bidirectional inside a block
of 32 tokens and causal across blocks, so a finished block's rows never change, and the
native cache-aware split already sends only the rows the cloud needs.

| | Exp24 | Exp25 |
| --- | --- | --- |
| Model | nvidia/Nemotron-Labs-Diffusion-8B | inclusionAI/LLaDA2.0-mini |
| Revision | 16c67f0560b912e93e0cabb6e0c4f5c3086d95fc | dad945cac317da394b390f82c7b40691d8a881ed |
| Layers, hidden size | 34, 4,096 (dense) | 20, 2,048 (MoE: 256 experts, 8 + 1 shared per token) |
| Split (default) | after layer 7 (about 20%) | after layer 4 (20%) |
| Decoding | released `generate()`: block 32, threshold 0.9, greedy | released loop: block 32, 32 steps, threshold 0.95 |
| transformers | 5.0.0 (env `~/venvs/dasr-nemotron`) | 4.57.1 (env `~/venvs/dasr-llada2`) |

## What the models' code does (read before writing Exp24/25)

- **Nemotron** (`modeling_nemotron_labs_diffusion.py`, `generate()`): a causal prefill of
  the prompt fills the KV cache; each denoising step runs only the current block's 32 rows
  against the cache without updating it (`use_cache=False`); after the block, one causal
  forward over the same 32 rows writes them into the cache and picks the first token of
  the next block. That extra forward per block is a round trip in a split, and cannot be
  merged into the next step: the next block starts with the token it produces.
- **LLaDA2.0-mini** (`modeling_llada2_moe.py`, `generate()`): no cache; every step runs the
  prompt, all finished blocks and the current block (block-causal mask). Its forward only
  accepts a square mask, so it cannot be called with a cache:
  `src/blockcausal_split.py: llada2_generate` copies the loop and adds `mode="cached"`,
  which calls the decoder layers directly (prefill of the full prompt blocks; at the first
  step of a block, the finished block is recomputed together with the new block's rows).
- **LLaDA2.0-mini sampling:** at this revision `_sample_with_temperature_topk_topp` has no
  greedy branch: `temperature=0.0` skips the scaling and draws with `torch.multinomial`
  (temperature 1). Every answer is seeded (SEED=42) so split and unsplit runs draw the same
  numbers; `LLADA2_SAMPLER=greedy` runs an argmax check of the copied loop.
- **LLaDA2.0-mini `eos_early_stop=True`** (used in its model card) returns `x` instead of
  `cur_x` and includes the prompt; Exp25 keeps the default `False`.
- The released LLaDA2.0-mini `generate()` cannot run split: it keeps the tokens on the
  embedding's GPU and samples from logits on the head's GPU. `window_split` uses the copied
  loop instead; `window` (unsplit) checks that the copy gives the released tokens.
- `src.split_runtime.model_parts` does not know either model; `blockcausal_parts` matches
  them by `config.model_type`.

## Variants and evidence

Nemotron: `ref` (released, unsplit), `split_bf16`, `split_int8_abs`, `split_int4_group`.
LLaDA2.0-mini: `ref`, `window`, `cached` (unsplit), `window_split` (no cache, split),
`split_bf16`, `split_int8_abs`, `split_int4_group` (cached loop, split).

Per forward (`steps.csv`): `rows_sent`, `rows_exact_dup` (rows bit-identical to the row last
sent for the same position: the only rows DASR's exact row reuse could still skip),
`rows_near_dup` (within 1e-3 relative), `pos_lo`/`pos_hi` (`pos_hi` = rows a split without
any cache would send). Per variant (`summary.csv`): accuracy, answers identical to `ref` and
to the exact reference, forwards (= round trips), rows and MB per answer, exact-duplicate
share, DASR rows per answer, no-cache rows and MB per answer. LLaDA2.0-mini also writes
`routing.csv`: per cloud-side MoE layer, how many tokens of the first forward keep the same
top-8 experts with INT8/INT4 rows as with bf16 rows.

The claim holds if, for `split_bf16`, `exact_dup_share` is 0 (or negligible) and
`dasr_rows_per_answer` equals `rows_per_answer`. Gate: `split_bf16` must give the tokens of
the same loop unsplit (`ref` for Nemotron, `cached` for LLaDA2.0-mini); otherwise the run stops.

Not measured here: time (the probe synchronizes the GPUs at every forward) and downlink
bytes (only the per-forward header is counted). Latency comes later, on idle GPUs.

## How to run (lab server, from dasr_experiments/)

    bash envs/setup_blockcausal_envs.sh               # once: two venvs reusing the base torch
    nohup bash experiments/run_exp24.sh > exp24.log 2>&1 &
    nohup bash experiments/run_exp25.sh > exp25.log 2>&1 &

Both can run at once: Exp24 uses cloud GPU 1 and edge GPU 2, Exp25 cloud GPU 2 and edge
GPU 1 (`GPUS=` to change). Each downloads its model if missing (17 GB / 33 GB), waits until
the GPUs have enough free memory (other jobs may keep running: these runs do not measure
time), runs a smoke test (2 answers, 64 tokens; stops if the bf16 split changes a token),
then 10 GSM8K answers of 256 tokens (`N=100` for more).

If the GPUs stay busy: `NEED_CLOUD=` / `NEED_EDGE=` (MiB) lower the free-memory thresholds
(defaults: Nemotron 19000/6000, LLaDA2.0-mini 34000/8000; weights alone are about 16 and 31 GiB),
and `GPUS=<one id>` runs edge and cloud layers on one GPU, which gives the same rows, bytes and
answers (only timing would differ, and timing is not measured here).

Outputs: `outputs/exp24_nemotron_gsm8k[_smoke]/`, `outputs/exp25_llada2_gsm8k[_smoke]/`.
