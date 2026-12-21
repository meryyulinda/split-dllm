# DASR: Diffusion-Aware Split Runtime for dLLMs

Code and results for running a **diffusion large language model (dLLM) split between an edge device and a cloud server**, without retraining. The edge runs the embedding and the first layers, the cloud runs the remaining layers and the sampler, and the hidden state at the split has to cross the network at every denoising step.

**Idea.** A training-free dLLM cache runs on both sides of the split, and the edge sends only the boundary rows that the cloud's cache will recompute or read. Two caches are supported.
* **dLLM-Cache backend** ([dLLM-Cache](https://github.com/maomaocun/dLLM-cache), feature caching). Between prompt refreshes the cloud takes everything about the prompt from its own cache, so only the answer rows are sent. It keeps the model's own sampler (temperature > 0).
* **Fast-dLLM backend** ([Fast-dLLM](https://github.com/NVlabs/Fast-dLLM), block-wise key/value cache with parallel decoding). Only the rows of the current block are sent, and parallel decoding cuts the number of steps, and thus of round trips, about threefold. Greedy decoding.

With bf16 rows the answer is identical to running the same cache without a split (exact tier). Quantizing the rows to INT8 or INT4 saves more bytes without a significant change in accuracy (approximate tier).

**Why split at all?** For one user, cloud-only inference is always faster, because a split needs one network round trip per denoising step. But every layer the edge runs is work the cloud's GPU no longer does. With the split after layer 20 and 16 concurrent users, one cloud GPU serves 2.8 times as many answers per hour as with cloud-only inference with Fast-dLLM, each in about a third of the time, and 2.3 times as many with dLLM-Cache. DASR makes the bytes and round trips of such a split affordable.

**Models.** Dream-v0-Instruct-7B (primary), LLaDA-8B-Instruct, and iLLaDA-8B-Instruct (2026) with its official variable-length decoding. **Hardware.** NVIDIA RTX A6000 GPUs for the prototype (edge and cloud), and a real deployment of the final framework over the Internet: a rented RTX 3060 (12 GB) in Texas as the edge and a rented RTX A6000 (240 W power limit) in California as the cloud. Emulated latencies assume an edge 3× slower than an A6000.

## Main results

Dream, split after layer 4, latency emulated at 100 Mbit/s with a 20 ms round trip and the edge 3× slower than an A6000. Times measured on a real RTX 3060 are under *Real deployment* below.

| Workload | Configuration | Accuracy | Data sent per answer | Latency |
|---|---|---:|---:|---:|
| GSM8K (30) | Conventional split (bf16) | 83% | 641 MB | 78 s |
| | DASR + dLLM-Cache (bf16, exact) | 80% | 479 MB | 62 s |
| | DASR + dLLM-Cache (INT8 / INT4) | 80% / 80% | 240 / 123 MB | 42 / 33 s |
| | DASR + Fast-dLLM (bf16 / INT8) | 80% / 80% | 35 / 17 MB | 8.9 / 6.9 s |
| | Cloud-only + Fast-dLLM | 80% | – | 3.5 s |
| HotpotQA (30, ~1,530-token prompts) | Conventional split (bf16) | 63% | 1,525 MB | 167 s |
| | DASR + dLLM-Cache (bf16 / INT8) | 60% / 63% | 184 / 92 MB | 31 / 23 s |
| | DASR + Fast-dLLM (bf16 / INT8) | 60% / 67% | 49 / 24 MB | 5.7 / 3.7 s |
| | Cloud-only + Fast-dLLM | 60% | – | 1.3 s |

* **Accuracy.** No configuration changes accuracy significantly (exact McNemar test), also on 100 GSM8K and 164 HumanEval problems. Lowering Fast-dLLM's threshold γ is the exception on HumanEval (59% with one token per step, 53% at γ = 0.8, 47% at γ = 0.7), so it is opt-in.
* **iLLaDA (2026).** Sending only the rows the cloud needs is exact on all 30 GSM8K problems. Because finished blocks join the cached prompt, the edge sends only 8% of the rows, and an answer takes 70% less time than with a conventional split at 100 Mbit/s. With Fast-dLLM, an answer takes about an eighth of the time of the official decoding.
* **Several users on one cloud GPU** (rented A6000, 16 concurrent users, 100 Mbit/s and 20 ms, edges emulated 3× slower than an A6000, no batching).
  * Fast-dLLM. Cloud-only inference serves 1,353 answers per hour at 43.0 s per answer. With the split after layer 20, the GPU serves 3,737 answers per hour at 15.6 s.
  * dLLM-Cache. Cloud-only inference stays at about 240 answers per hour whatever the number of users, and with 16 users it runs out of GPU memory. With the split after layer 20, the GPU serves 568 answers per hour at 101 s. These runs decode greedily so that the replayed edges match, and the users' steps take turns on the GPU because the released dLLM-Cache keeps one cache object per process.
  * Sharing the GPU changes no answer with either backend.
* **Real deployment** (Exp26: rented RTX 3060 in Texas, A6000 in California, about 64 ms round trip, 190 Mbit/s uplink and 4 Mbit/s downlink, first 10 GSM8K problems, dLLM-Cache with the adaptive refresh rule).
  * With the split after layer 4, an answer takes 15 s with Fast-dLLM and 56 s with dLLM-Cache, and after layer 20, 16 s and 74 s. Both backends answer 8 of 10 correctly at both splits.
  * The 3060 uses 760 J per answer with Fast-dLLM and 3,027 J with dLLM-Cache after layer 4, more than half of it idle draw while it waits for the network and the cloud.
  * Codec controller on recorded traces (Step, campus Wi-Fi, T-Mobile LTE, applied to both directions by a relay on the edge). On T-Mobile it sends INT8 rows and cuts Fast-dLLM's time per answer by about a fifth. With dLLM-Cache (480 MB per answer in bf16) it picks INT8 on every trace, and answers become 1.4 to 1.7 times as fast. Allowing INT4 and the lower threshold makes Fast-dLLM answers about twice as fast, with about half the edge energy on T-Mobile.
* **Framework = prototype.** On the lab A6000s, the released framework (`dasr_framework/`) reproduces the prototype's Dream answers token for token on the first 10 GSM8K problems with both backends in bf16, and also with Fast-dLLM's plain INT8 and INT4 rows.
* **Redundancy.** A single new token changes almost every hidden row (Dream on 5 GSM8K answers with 256 steps: every committed token changes every answer row at every layer from the split on), so sending or reusing only "unchanged" rows saves less than 1% of the uplink. Dream's released cache adapter has an off-by-one prompt/answer boundary, which we fix.

## The DASR framework

`dasr_framework/` is the end-to-end runtime, with a cloud server for any number of edge devices and an edge client. It builds on the research code in `dasr_experiments/` (protocol, caches and split runtime in `dasr_experiments/src`, settings in `dasr_experiments/configs`) and writes its logs to `dasr_experiments/outputs/`.

```bash
cd split-dllm
# cloud (one GPU): both backends, split after layer 4, listens on 127.0.0.1:7000
CUDA_VISIBLE_DEVICES=1 python -m dasr_framework.cloud --split 4 --port 7000
# edge (another GPU or machine; for a remote machine use an SSH tunnel, see dasr_experiments/experiments/EXP21_NOTES.md)
CUDA_VISIBLE_DEVICES=2 python -m dasr_framework.edge --cloud 127.0.0.1:7000 --prompt "What is 17 * 23?"
```

From `dasr_experiments/`, run the same commands with `PYTHONPATH=..` in front.

```python
from dasr_framework.edge import DASREdge, Request
edge = DASREdge("127.0.0.1:7000", split=4)
out = edge.generate(Request("What is 17 * 23?"))                     # Fast-dLLM, codec chosen from the link
out = edge.generate(Request("Write a haiku.", temperature=0.1))      # sampling selects dLLM-Cache
print(out["text"], out["latency_s"], out["up_mb"], out["codec_steps"])
```

For every request, the edge
* **selects the backend.** dLLM-Cache when the application samples (temperature > 0) or needs the model's official decoding, Fast-dLLM otherwise.
* **chooses the codec** (`codec="auto"`). bf16 for the first two steps, then plain INT8 (or INT4 with `allow_int4=True`) if that shortens a step by more than 10%, estimated from its own measurements of the link. A fixed codec (`bf16`, `int8`, `int4`, `int8_delta`) is also possible.
* **lowers γ** (Fast-dLLM, opt-in with `allow_lower_gamma=True`) at steps at which the link takes more than half of the step time.
* **refreshes the dLLM-Cache** with the adaptive rule by default, because the task of a request is unknown (`refresh="official"` uses dLLM-Cache's GSM8K schedule).

The cloud serves every connection in its own thread and CUDA stream on one copy of the model (no batching). Fast-dLLM answers run concurrently, dLLM-Cache answers one at a time. The wire protocol is in `dasr_experiments/src/remote_split.py`.

Smoke test (one GPU; checks the framework's answers against the prototype's; `N=10 TAG=n10` gives the 10-problem check in `outputs/dasr_smoke_n10`):
```bash
cd split-dllm/dasr_experiments
GPU=1 N=10 TAG=n10 nohup bash experiments/run_dasr_smoke.sh > dasr_smoke.log 2>&1 &
```

## Repository layout

```
dasr_framework/                  the DASR framework (cloud server, edge client, codecs, codec controller)
dasr_experiments/
  configs/experiment_config.py   all settings (models, GPUs, experiment parameters)
  src/                           split runtime, protocol, caches, codecs, network emulator, iLLaDA support
  experiments/                   one script per experiment, run_*.sh launchers, EXP*_NOTES.md
  outputs/                       results, one folder per experiment run
  data/                          first 200 GSM8K test problems, first 100 HotpotQA dev questions
  tools/                         edge GPU benchmark, phone trace tools
  envs/                          environments for the block-diffusion models
```

| Script | Purpose | Results |
|---|---|---|
| `exp1`–`exp7d` | How hidden states change across denoising steps; static split; row reuse | `outputs/exp*_entropy`, `exp7c` |
| `exp2b` | Layer-by-layer drift on 5 GSM8K problems with 256 steps (Dream) | `outputs/exp2b_drift_gsm8k` |
| `exp10d`, `exp12a` | Answer quality of cache refresh policies (Dream, LLaDA; 100 GSM8K) | `outputs/exp10d_T0.1`, `exp12a_llada_T0` |
| `exp10e` | The prompt-tail fix on HotpotQA | `outputs/exp10e_hotpotqa_T0.1` |
| `exp11` (+ `exp11b`, `exp11c`) | Two-GPU prototype, dLLM-Cache backend; network emulation; tables and figures | `outputs/exp11_*_clean`, `exp11c` |
| `exp13` | Two-GPU prototype, Fast-dLLM backend | `outputs/exp13_*_b32` |
| `exp16` | Real TCP through a network emulator, which checks the latency model | `outputs/exp16_*` |
| `exp17` | Cloud work saved per split layer (GSM8K; HotpotQA with `run_exp17_hotpotqa.sh`) | `outputs/exp17_offloading_*` |
| `exp18` | Earlier codec controller (bf16 or INT8 deltas) on recorded uplink traces; superseded by Exp26 | `outputs/exp18_controller_*` |
| `exp19` | Plain INT8 / INT4 quantization (latency with `exp19_clean_latency.py`) | `outputs/exp1[13]_*_baselines`, `exp19_clean_latency.csv` |
| `exp20` | Quality on 100 GSM8K (3 seeds) and HumanEval (`exp20_summary.py`); Fast-dLLM γ sweep and dLLM-Cache demonstration schedule (`run_t3_lab.sh`, `run_lab_extras.sh`) | `outputs/exp20_*` (γ 0.8 and demo schedule on HumanEval: `*_humaneval_t3b`) |
| `exp21` | Earlier deployment: RTX 3060 in Korea, cloud in the lab; superseded by Exp26 | `outputs/exp21_deploy_*` |
| `exp22` | Several users on one cloud GPU (multi-user edge emulation), both backends on the rented A6000 (`run_cloud_queue.sh`) | `outputs/exp22_multiuser_a6000_fast`, `exp22_multiuser_a6000_dllm` (earlier lab run: `exp22_multiuser_lab_replay`) |
| `exp23` | HotpotQA, both backends (`exp23_tables.py`) | `outputs/exp11_hotpotqa_*`, `exp13_dream_hotpotqa_*` |
| `exp24`, `exp25` | Block-diffusion models with a built-in exact cache (Nemotron-Labs-Diffusion-8B, LLaDA2.0-mini) | `outputs/exp24_nemotron_gsm8k`, `exp25_llada2_gsm8k` |
| `exp26` | The final framework on a rented RTX 3060 (edge) and A6000 (cloud): timing, energy and link at splits 4 and 20 (R1), codec controller on recorded traces with both backends (R5). Run with `run_r1r5.sh`, step by step in `RUNS_DEC12.md` | `outputs/exp26_traces_r1_3060_{k4,k20_fast,k20_dllm}`, `exp26_traces_r5_3060`, `link_probe_3060.csv`, `env_*.txt`, `gpu_monitor_*.csv`, `rented_machines_dec12.csv` (earlier runs: `exp26_traces_vast_3060`, `first_3060`) |
| `dasr_smoke` | The framework against the prototype, token for token (lab A6000s, 10 GSM8K problems) | `outputs/dasr_smoke_n10` |
| `run_illada.sh` | iLLaDA with both backends (`illada_smoke.py`, then `exp11` and `exp13` with the model set to `illada`) | `outputs/illada_smoke`, `exp11_illada_gsm8k_k4_t2048_T0`, `exp13_illada_gsm8k_k4_t2048_b32` |

Each experiment from Exp13 on has an `experiments/EXP*_NOTES.md` (iLLaDA: `ILLADA_NOTES.md`) with its question, setup and how to run it. Folders without `_entropy`, `_clean` or a later tag are earlier runs (older sampler, or GPUs shared with other jobs) kept for reference only.

## Reproducing

```bash
git clone https://github.com/meryyulinda/split-dllm.git
cd split-dllm/dasr_experiments
conda create -n dream python=3.10 -y && conda activate dream
pip install -r requirements_dream.txt accelerate==1.15.0 nvidia-ml-py pyarrow
git clone https://github.com/maomaocun/dLLM-cache.git ../../dLLM-cache-official && git -C ../../dLLM-cache-official checkout 17235bf
git clone https://github.com/NVlabs/Fast-dLLM.git ../../Fast-dLLM && git -C ../../Fast-dLLM checkout a9b81e4
```

On a fresh machine, `ROLE=cloud bash experiments/setup_dasr_machine.sh` (or `ROLE=edge`) installs exactly the versions of the December 2026 runs (Python 3.10, PyTorch 2.5.1+cu124, Transformers 4.46.2, Accelerate 1.15.0, the two cache commits above and Dream snapshot 05334cb), checks GPU memory and records the machine in `outputs/env_<role>.txt`. On rented machines, `experiments/vast_watch_dec12.sh` (run on another machine) copies the results back while the runs go on and destroys each rented machine once its copy is verified.

Models and HotpotQA download automatically from Hugging Face. iLLaDA's model code runs with `trust_remote_code`, pinned to the reviewed revision in `src/illada_support.py`. Run the experiments from `dasr_experiments/`; settings are in `configs/experiment_config.py`. Every `experiments/run_*.sh` runs in the background and waits until its GPUs are idle, for example:

```bash
nohup bash experiments/run_exp11_clean.sh > exp11_clean.log 2>&1 &   # dLLM-Cache prototype, ~3 h
nohup bash experiments/run_exp13.sh > exp13.log 2>&1 &               # Fast-dLLM prototype
nohup bash experiments/run_exp22.sh > exp22.log 2>&1 &               # several users on one cloud GPU
SMOKE=1 nohup bash experiments/run_illada.sh > illada_smoke.log 2>&1 &   # iLLaDA, smoke test first
python experiments/exp11c_tables_figures.py                          # tables and figures (no GPU)
```

With `CUDA_VISIBLE_DEVICES=1,2`, GPU 1 is the cloud and GPU 2 the edge. Timing and energy are only valid if no other process is computing on these GPUs; the run scripts record `nvidia-smi pmon` logs to check this. The real-edge runs of Exp26 are described step by step in `experiments/RUNS_DEC12.md` (earlier runs: `experiments/EXP26_NOTES.md`).

## Notes

* Dream uses its official GSM8K sampling with dLLM-Cache (entropy order, temperature 0.1, top-p 0.9); at temperature 0 it often produces empty answers. With Fast-dLLM both models decode greedily, as in Fast-dLLM. iLLaDA uses its official variable-length decoding (blocks of 32 tokens appended until the end-of-sequence token, at most 2048 tokens), and all models receive the same prompt and answer extraction.
* Most latencies are emulated from measured GPU time and bytes, with the edge 3× slower than an A6000. On a real link with fixed throughput and delay (Exp16) the emulation is 3–10% optimistic, and Exp26 runs edge and cloud over the Internet on a real RTX 3060.
* The multi-user results emulate the users' edge devices (each replays the rows it computed alone, after waiting 3× its recorded edge time) and serve users without batching. With dLLM-Cache they decode greedily (temperature 0), which leaves 3 of 16 answers empty.
* Splitting does not make the prompt private, because the boundary activations still carry much of it.
* `requirements_llada.txt` is only needed for the early LLaDA scripts `exp7a`–`exp7c`.
