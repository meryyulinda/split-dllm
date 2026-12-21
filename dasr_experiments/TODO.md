# To do

## Now

- [X]  **Exp13: Fast-dLLM on the split** (DualCache + parallel decoding): `outputs/exp13_*_b32/`. Split ~10x faster than the static split, 2.0-2.4x cloud-only, accuracy unchanged.
- [X]  **Exp14 / Exp14b: block-start row reuse** (`EXP14_NOTES.md`, `EXP14B_NOTES.md`; `outputs/exp13_*_reuse/`, `_reuse2/`): truncates long answers even when only prompt rows are reused -> negative result, removed from the paper. Final Fast-dLLM configuration: DualCache + gamma 0.9 + INT8.
- [X]  **Exp13C: split exactness of Fast-dLLM** (`outputs/exp13c_exactness_dream_gsm8k_k4_t256/`): 30/30 identical to single-GPU Fast-dLLM -> in the paper (Fast-dLLM rows are exact tier).
- [X]  **Exp15: boundary leakage** (`outputs/exp15_leakage_dream/`, preliminary): at layer 4, 78-89% of private prompt tokens and ~100% of numbers recoverable; a deeper split only stops the untrained attack (linear inverter still 41-77% at layer 24). Decision (25 Nov): privacy is not a motivation of the paper; it appears only as a limitation (one sentence in Threats) and as future research, without new citations. Split layer stays at 4. Optional, only if privacy becomes a topic: rerun with `pip install datasets` (1,800 training prompts) and on LLaDA.
- [X]  Paper terms confirmed (25 Nov): dLLM-Cache backend / Fast-dLLM backend; exact / approximate tier = what the edge sends; backend selector, row selector, step schedule, block-start step, in-block step; readable configuration names (no codes); no "transmission"; block length n_block.
- [ ]  Paper: **verify the claims about other caches** in the related-work paragraph ("why dLLM-Cache and Fast-dLLM") against the papers: Sparse-dLLM, d2Cache and Elastic-Cache select tokens per layer from attention or drift statistics; dKV-Cache is in the key/value-caching family; FlashDLM needs an auxiliary autoregressive model. These come from Claude's reading, not from checking the papers.
- [ ]  Architecture figure (teammate redraw): brief `architecture_brief_for_teammate.md`, all labels confirmed, split layer 4.
- [X]  **Exp16: real network** (`EXP16_NOTES.md`; `outputs/exp16_{dllm_cache,fastdllm}_dream_gsm8k_k4_t256/`): split over real TCP through a network emulator (relay processes; 10/100/1000 Mbit/s, RTT 20 ms, s = 1). All 116 networked answers identical to the runs without network. Measured time = latency model on the same run +2.8-3.9% (max 4.0%), explained to within 0.4% by 2.5-3.1 ms per step (host copies, sockets) + 2.7% TCP/IP header bytes. Vs the runs without network (what the paper's latencies use): +2.7-9.7%, because compute of the cached configurations is up to 11% slower in the networked runs (cause not checked). Ranking unchanged. In the paper: RQ2 paragraph, Threats, future work.
- [X]  Paper term confirmed (25 Nov): "network emulator" for the relay (common term, not defined).
- [X]  **Exp17: offloading** (`EXP17_NOTES.md`; `outputs/exp17_offloading_{dllm_cache,fastdllm}_dream_gsm8k_t256/`): 10 GSM8K, split layers 2/4/8/14/20 vs cloud-only (same cache and decoding). Cloud work saved (bf16) at k=4: 17% dLLM-Cache / 6% Fast-dLLM; k=8: 29/20%; k=14: 45/41%; k=20: 60/66% (answers per cloud GPU up to 2.5x / 3.0x, cloud energy -51/-69%). Edge memory 2.8-2.9 GiB (k=4) to 9.8-10.0 GiB (k=20). Latency k=20 vs k=4: 1.2x / 1.3x at 100 Mbit/s, 1.03x / 1.09x at 10 Mbit/s. bf16 answers identical to cloud-only at every k (10/10). Decision (26 Nov): main split stays at layer 4; the sweep goes into RQ3 (RQ3 question extended).
- [X]  Paper terms confirmed (26 Nov): "cloud work saved", "cloud GPU time per answer", "answers per cloud GPU".
- [X]  Run commands: always start in the background (nohup) and wait by themselves until the GPUs are idle, so Mery can log out.
- [X]  **Exp18: live codec / gamma controller** (`EXP18_NOTES.md`; `outputs/exp18_controller_*`): Fast-dLLM, 10 GSM8K, four uplink traces (step 100/10 Mbit/s, phone Wi-Fi 45, T-Mobile 13, Verizon 6 Mbit/s). Codec per request is enough (within 1-4% of always INT8 where INT8 pays off); codec and gamma per step saves another 7-14% but leaves only 2-5/10 answers identical to bf16. Accuracy 80% everywhere. (The phone trace is campus Wi-Fi, labelled `phone_lte_lab`.)
- [X]  **Exp19: plain INT8 / INT4 baselines** (`EXP19_NOTES.md`; `outputs/exp1[13]_*_baselines`): cloud GPU shared with another job 03:20-08:32 -> latencies recomputed from clean compute (`exp19_clean_latency.py`, check within 1.3%). Plain INT8 sends 3-28% fewer bytes than INT8 deltas at no accuracy cost. Decision (29 Nov): plain INT8 / INT4 are DASR's approximate codecs; INT8 deltas stay as the alternative.
- [X]  **Exp20: breadth** (`outputs/exp20_*`, `exp20_summary.py`): 100 GSM8K x 3 seeds (identical answers across seeds -> one-seed McNemar), HumanEval 164. No significant change except Fast-dLLM gamma 0.7 on HumanEval (59.1 -> 47.0%, p = 0.002). Decision (29 Nov): lowering gamma is opt-in.
- [X]  **Exp21: two programs, real deployment** (`EXP21_NOTES.md`; `outputs/exp21_deploy_*`): lab check identical to single process; RTX 3060 in Korea over the Internet (SSH tunnel): accuracy kept, 3060 = 3.7-3.8x slower than an A6000 (supports s = 3), path fit 112 ms / 89 Mbit/s (= "measured link").
- [X]  **Exp22: several users on one cloud GPU** (`EXP22_NOTES.md`; `outputs/exp22_multiuser_lab_replay`): multi-user edge emulation (replayed edge devices). 16 users: split after layer 20 serves 3,369 answers/h at 17.3 s vs cloud-only 1,365/h at 42.5 s; split 4 levels off with cloud-only. Same answers for any number of users. First run (`_lab`, shared edge GPU) superseded.
- [X]  **Exp23: HotpotQA** (`EXP23_NOTES.md`; `outputs/exp11_hotpotqa_*`, `exp13_dream_hotpotqa_*`, `exp23_tables.py`): public long-prompt task, 30 questions, ~1,530-token prompts. DASR + dLLM-Cache sends 87% fewer bytes than the static split, exact; no significant accuracy change.
- [X]  Paper terms confirmed (27-29 Nov): codec per request / codec per step / codec and gamma per step; request = one prompt and its answer; plain INT8 / INT4; measured link; standard link; multi-user edge emulation; RQ4 "Cloud Work Saved and Served Users".
- [X]  **DASR framework** (`dasr/`: cloud server, edge client, backend selector, codec controller, plain codecs; protocol in `src/remote_split.py`).
- [ ]  Run the framework smoke test: `nohup bash experiments/run_dasr_smoke.sh > dasr_smoke.log 2>&1 &` (one GPU, ~15-25 min); check `outputs/dasr_smoke/report.json`.
- [ ]  Exp17 on HotpotQA: `nohup bash experiments/run_exp17_hotpotqa.sh > exp17_hotpotqa.log 2>&1 &` -> add the HotpotQA point to RQ4.

## For a strong SIGCOMM submission

- [X]  **(a) Show when splitting is the right choice.** Exp17 (cloud work saved per split layer) and Exp22 (several users on one cloud GPU: 2.5x the answers per hour with the split after layer 20). Paper reframed (29 Nov): the question stays cross-step redundancy; serving more users per cloud GPU is why one splits.
- [ ]  **(a2) Batching.** Exp22 serves users without batching, for cloud-only and split alike. Next: a capacity measurement of the cloud's step time for 1-32 batched users (all layers vs layers 5-28 vs 21-28; ~half a day, one GPU), later full batched serving.
- [X]  **(b) Real network instead of the analytical model.** Exp16 (network emulator), Exp18 (Wi-Fi / LTE traces), Exp21 (RTX 3060 in Korea over the Internet). Still open: lossy links, overlap of transfer with computation, a cellular trace from the phone (Wi-Fi off), and a few real edges at once to check one point of Exp22 (4-8 rented RTX 3060, < $3).
- [X]  **(c) Live network-aware controller.** Exp18; in the framework as `dasr/controller.py` (codec per request, gamma opt-in).
- [X]  **(d) Stronger baselines.** Exp19: plain per-row INT8 and group-wise INT4 quantization (what split systems use). Still open, optional: RAC-style residual quantization, SmoothQuant-style activation quantization.
- [X]  **(e) Breadth.** Exp20 (100 GSM8K, 3 seeds, HumanEval), Exp23 (HotpotQA). Still open, optional: a knowledge benchmark (MMLU).
- [ ]  **(f) Later: privacy follow-up.** Run the cloud part under GPU confidential computing (H100 CC; keeps outputs exact) or design step-aware noise for dLLM boundaries; measure per-step overhead.

## Paper format for SIGCOMM

- [ ]  ACM conference template, ≤ 12 pages body (references/appendices extra), letter size, 10 pt. The 29 Nov draft is 14 pages in the IEEE stand-in (more in ACM); cuts 1-6 agreed (background, method details to a text-only appendix, formulation, quality table, LLaDA block to text, wording). No tables or figures in the appendix.
- [ ]  Double-blind: no names, affiliations, acknowledgments or repo links; neutral file names.
- [ ]  Ethics statement in the main body (desk reject without one).
- [ ]  Submit the .bbl file; disclose generative-AI use. (Abstract: 200 words since 29 Nov.)
- [ ]  Bibliography: check authors of the new entries (HotpotQA, HumanEval, Mahimahi) and of all others.
- [ ]  Deadline: SIGCOMM 2027 CFP not out yet (2026 cycle: abstract Jan 30, paper Feb 6).

## Smaller items

- [X]  Paper: choose the adaptive-refresh wording (original / condensed / middle); remove the `geometry` line; add `cobbe2021gsm8k` to the bib.
- [X]  Repo: replace README with the short version; delete `exp11c_save_emulation.patch`, `untitled.ipynb`, `try_llada.py`, old logs.
- [ ]  Optional: confirm that the `llada` and `dream` environments give identical LLaDA text (Exp12A, 3 questions).
- [ ]  Later: cost-aware refresh rule (weigh prompt/answer refreshes by their share).
