# iLLaDA-8B-Instruct through DASR (RQ6)

**Why.** iLLaDA (GSAI-ML, June 2026) is the newest fully bidirectional base dLLM. Running the
same RQ6 measurements as on LLaDA shows that DASR is not tied to the two 2025 models.

**Model.** `GSAI-ML/iLLaDA-8B-Instruct`, pinned to revision
`5769f049224b2cff61106ebce0429ede5deeb434` (the reviewed `modeling_illada.py`; it runs with
`trust_remote_code`). It has 32 layers, d = 4096, 8 KV heads, mask id 5 and a tied output head.
Its authors say it reuses LLaDA's inference code with `mask_id = 5`.

**What was added** (`src/illada_support.py` and small branches elsewhere)

| Piece | Choice |
|---|---|
| Sampler | LLaDA's official sampler (`llada_generate(arch="illada")`): low-confidence remasking, T = 0, blocks of 8, 256 steps, mask id 5 |
| Split | `model_parts`: arch `illada`, no logit shift (row i predicts token i), so no prompt-tail correction |
| dLLM-Cache | Official Dream hook (Hugging Face-style layers) on `model.layers`. The hook hard-codes Dream's key width (`dim // 7`), so we load a copy with that one expression set to the cached keys' width (`illada_cache_api`). The schedule is LLaDA's Kp = 50, Kr = 7, plus the adaptive rule. |
| Fast-dLLM | Fast-dLLM has no iLLaDA model. `enable_dual_cache` ports its DualCache semantics (full forward returns K/V; in-block forward writes the block's K/V in place and attends to the whole cache at absolute RoPE positions). Calls follow Fast-dLLM's LLaDA convention, so `kv_generate` and the split hooks are unchanged. |

**Checks** (`experiments/illada_smoke.py`, one GPU, a few minutes)

- **Prompt and mask.** The chat template and mask token must be right.
- **Hook exactness.** `Kp = Kr = 1` through the hook equals no cache, token for token. Dream and LLaDA passed this in Exp12A's `F_full`.
- **DualCache port, no cache.** The patched forward without a cache equals iLLaDA's own forward, bit for bit.
- **DualCache port, in block.** An in-block forward equals the full forward on that block, up to bf16 kernel rounding (argmax agreement ≥ 90%).

In the split runs, Exp11's `C0_cache_refresh_all` repeats the hook check, and S1/C2/C3 repeat the usual exactness checks.

**Run** (from `dasr1/`, smoke first):

```bash
SMOKE=1 nohup bash experiments/run_illada.sh > illada_smoke.log 2>&1 &
# check: "ILLADA SMOKE PASSED", C0/C2/C3/S1 marked EXACT, sensible answers
nohup bash experiments/run_illada.sh > illada.log 2>&1 &
```

Outputs:
- `outputs/exp11_illada_gsm8k_k4_t256_T0/`
- `outputs/exp13_illada_gsm8k_k4_t256_b32/`
- `outputs/exp12a_illada_T0/` (100 questions without a split; `QUALITY=0` skips it)

The defaults are `GPUS=1,2` (cloud, edge). The script waits until both GPUs are idle.
