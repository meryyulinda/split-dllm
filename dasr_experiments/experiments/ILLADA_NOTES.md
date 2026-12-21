# iLLaDA-8B-Instruct through DASR (RQ6)

**Why.** iLLaDA (GSAI-ML, June 2026) is the newest fully bidirectional base dLLM. Running the
same RQ6 measurements as on LLaDA shows that DASR is not tied to the two 2025 models.

**Model.** `GSAI-ML/iLLaDA-8B-Instruct`, pinned to revision
`5769f049224b2cff61106ebce0429ede5deeb434` (the reviewed `modeling_illada.py`; it runs with
`trust_remote_code`). It has 32 layers, d = 4096, 8 KV heads, mask id 5 and a tied output head.
Its authors say it reuses LLaDA's inference code with `mask_id = 5`.

**Decoding.** iLLaDA-Instruct is fine-tuned for variable-length generation. Its official GSM8K
decoding (ML-GSAI/LLaDA `eval_illada.sh`, `gsm8k_cot_reasoning`) is LLaDA's sampler run on
one block of 32 masks appended to the text so far, with no masks for later blocks:
- one token per step;
- generation stops at the block that contains the end-of-sequence token, up to 2048 tokens;
- the logit of the next `</think>` token is raised by 100·(length/2048)³.

The same decoding with LLaDA's fixed-length setting (256 tokens, masks for the whole answer)
let iLLaDA think past the budget: 1 of 3 smoke-test answers were right. With 1024 fixed tokens,
8 of 20 were right (`illada_length_probe.py`).

**What was added** (`src/illada_support.py` and small branches elsewhere)

| Piece | Choice |
|---|---|
| Sampler | `illada_var_generate`: the official decoding above, one `llada_generate(arch="illada")` call per block (mask id 5, low-confidence, T = 0) |
| Split | `model_parts`: arch `illada`, no logit shift (row i predicts token i), so no prompt-tail correction |
| dLLM-Cache | Official Dream hook (Hugging Face-style layers) on `model.layers`. The hook hard-codes Dream's key width (`dim // 7`), so we load a copy with that one expression set to the cached keys' width (`illada_cache_api`). The sequence grows, so the cache session (and the split link) restart at every block. The prompt plus the finished blocks form the cached "prompt", and the current block is the answer part. Kp = 50, Kr = 7 (LLaDA's schedule) and the adaptive rule apply within each 32-step block. |
| Fast-dLLM | Fast-dLLM has no iLLaDA model. `enable_dual_cache` ports its DualCache semantics, and `kv_generate_var` runs its block decoding on the same variable-length schedule. With no later blocks, DualCache caches everything before the block. F0 (no cache, one token per step) is the official decoding. |

**Checks** (`experiments/illada_smoke.py`, one GPU, a few minutes)

- **Prompt and mask.** The chat template and mask token must be right.
- **Official accuracy.** The official decoding must reach at least 70% on 10 GSM8K questions
  (the authors report 89% on the full test set).
- **Hook exactness.** `Kp = Kr = 1` through the hook equals no cache, token for token. Dream and LLaDA passed this in Exp12A's `F_full`.
- **DualCache port, no cache.** The patched forward without a cache equals iLLaDA's own forward, bit for bit.
- **DualCache port, in block.** An in-block forward equals the full forward on that block, up to bf16 kernel rounding (argmax agreement ≥ 90%).

In the split runs, Exp11's `C0_cache_refresh_all` repeats the hook check, and S1/C2/C3 repeat the usual exactness checks.

**Run** (from `dasr_experiments/`, smoke first):

```bash
SMOKE=1 nohup bash experiments/run_illada.sh > illada_smoke.log 2>&1 &
# check: "ILLADA SMOKE PASSED", C0/C2/C3/S1 marked EXACT, sensible answers
nohup bash experiments/run_illada.sh > illada.log 2>&1 &
```

Outputs:
- `outputs/exp11_illada_gsm8k_k4_t2048_T0/`
- `outputs/exp13_illada_gsm8k_k4_t2048_b32/`

Exp12A does not run iLLaDA: its fixed-length trajectory comparison does not apply. iLLaDA's
accuracy comes from Exp11 and Exp13 (30 questions each).

The defaults are `GPUS=1,2` (cloud, edge). The script waits until both GPUs are idle.
