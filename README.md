# DASR: Diffusion-Aware Split Computing for dLLMs

Code and results for running a **diffusion large language model (dLLM) split between an edge device and a cloud server**, without retraining. The edge runs the embedding and the first layers, the cloud runs the remaining layers and the sampler, and the hidden state at the split has to cross the network at every denoising step.

**Idea.** A training-free dLLM cache runs on both sides of the split, and the edge sends only the boundary rows that the cloud's cache will recompute or read. Two caches are supported:
* **dLLM-Cache backend** ([dLLM-Cache](https://github.com/maomaocun/dLLM-cache), feature caching): between prompt refreshes the cloud takes everything about the prompt from its own cache, so only the answer rows are sent. Keeps the model's own sampler (temperature > 0).
* **Fast-dLLM backend** ([Fast-dLLM](https://github.com/NVlabs/Fast-dLLM), block-wise key/value cache + parallel decoding): only the rows of the current block are sent, and parallel decoding cuts the number of steps, and thus of round trips, about threefold. Greedy decoding.

With bf16 rows the answer is identical to running the same cache without a split (exact tier). Quantizing the rows to INT8 or INT4 saves more bytes without a significant change in accuracy (approximate tier).

**Why split at all?** For one user, cloud-only inference is always faster, because a split needs one network round trip per denoising step. But every layer the edge runs is work the cloud's GPU no longer does: with the split after layer 20, one cloud GPU serves 2.5 times as many concurrent users as with cloud-only inference, and each of them gets the answer sooner. DASR makes the bytes and round trips of such a split affordable.

**Models:** Dream-v0-Instruct-7B and LLaDA-8B-Instruct. **Hardware:** NVIDIA RTX A6000 GPUs (edge and cloud), an RTX 3060 rented in Korea as a real edge device.

## Main results

Dream, split after layer 4, latency emulated at 100 Mbit/s, 20 ms round trip, edge 3× slower than an A6000 (an RTX 3060 measured 3.7–3.8×).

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

* No configuration changes accuracy significantly (exact McNemar test), also on 100 GSM8K and 164 HumanEval problems; lowering Fast-dLLM's threshold γ to 0.7 is the exception on HumanEval (−12 points), so it is opt-in.
* **Several users on one cloud GPU** (Fast-dLLM, 16 concurrent users, standard link): cloud-only inference serves 1,365 answers per hour at 42.5 s per answer; with the split after layer 20, 3,369 answers per hour at 17.3 s.
* **Real deployment:** edge (RTX 3060, Korea) and cloud (lab, Taiwan) as two programs over the Internet keep the prototype's accuracy.
* A single new token changes almost every hidden row, so sending or reusing only "unchanged" rows saves under 2%; Dream's released cache adapter has an off-by-one prompt/answer boundary, which we fix.

## The DASR framework

`dasr1/dasr/` is the end-to-end runtime: a cloud server for any number of edge devices and an edge client.

```bash
cd split-dllm/dasr1
# cloud (one GPU): both backends, split after layer 4, listens on 127.0.0.1:7000
CUDA_VISIBLE_DEVICES=1 python -m dasr.cloud --split 4 --port 7000
# edge (another GPU or machine; for a remote machine use an SSH tunnel, see experiments/EXP21_NOTES.md)
CUDA_VISIBLE_DEVICES=2 python -m dasr.edge --cloud 127.0.0.1:7000 --prompt "What is 17 * 23?"
```

```python
from dasr.edge import DASREdge, Request
edge = DASREdge("127.0.0.1:7000", split=4)
out = edge.generate(Request("What is 17 * 23?"))                     # Fast-dLLM, codec chosen from the link
out = edge.generate(Request("Write a haiku.", temperature=0.1))      # sampling -> dLLM-Cache
print(out["text"], out["latency_s"], out["up_mb"], out["codec_steps"])
```

Per request the edge
* **selects the backend:** dLLM-Cache when the application samples (temperature > 0) or needs the model's official decoding, Fast-dLLM otherwise;
* **chooses the codec** (`codec="auto"`): bf16 for the first two steps, then INT8 (or INT4 with `allow_int4=True`) if that shortens a step by more than 10%, estimated from its own measurements of the link; or a fixed codec (`bf16`, `int8`, `int4`, `int8_delta`);
* **lowers γ** (Fast-dLLM, opt-in with `allow_lower_gamma=True`) at steps at which the link takes more than half of the step time.

The cloud serves every connection in its own thread and CUDA stream on one copy of the model (no batching); Fast-dLLM answers run concurrently, dLLM-Cache answers one at a time. Protocol: `src/remote_split.py`. Smoke test (one GPU, checks answers against the experiments): `nohup bash experiments/run_dasr_smoke.sh > dasr_smoke.log 2>&1 &`.

## Repository layout

```
dasr1/
  dasr/                          the DASR framework (cloud server, edge client, codecs, controller)
  configs/experiment_config.py   all settings (models, GPUs, experiment parameters)
  src/                           split runtime, protocol, caches, codecs, network emulator
  experiments/                   one script per experiment, run_*.sh launchers, EXP*_NOTES.md
  outputs/                       results, one folder per experiment run
  data/                          first 200 GSM8K test problems, first 100 HotpotQA dev questions
  tools/                         edge GPU benchmark, phone trace tools
```

| Script | Purpose | Results |
|---|---|---|
| `exp1`–`exp7d` | How hidden states change across denoising steps; static split; row reuse | `outputs/exp*_entropy`, `exp7c` |
| `exp10d`, `exp12a` | Answer quality of cache refresh policies (Dream, LLaDA; 100 GSM8K) | `outputs/exp10d_T0.1`, `exp12a_llada_T0` |
| `exp11` (+ `exp11b`, `exp11c`) | Two-GPU prototype, dLLM-Cache backend; network emulation; tables and figures | `outputs/exp11_*_clean`, `exp11c` |
| `exp13` | Two-GPU prototype, Fast-dLLM backend | `outputs/exp13_*_b32` |
| `exp16` | Real TCP through a network emulator: checks the latency model | `outputs/exp16_*` |
| `exp17` | Cloud work saved per split layer (GSM8K; HotpotQA: `run_exp17_hotpotqa.sh`) | `outputs/exp17_offloading_*` |
| `exp18` | Live codec / γ controller on recorded uplink traces | `outputs/exp18_controller_*` |
| `exp19` | Plain INT8 / INT4 quantization (latency: `exp19_clean_latency.py`) | `outputs/exp1[13]_*_baselines`, `exp19_clean_latency.csv` |
| `exp20` | Quality on 100 GSM8K (3 seeds) and HumanEval (`exp20_summary.py`) | `outputs/exp20_*` |
| `exp21` | Edge and cloud as two programs; RTX 3060 in Korea over the Internet | `outputs/exp21_deploy_*` |
| `exp22` | Several users on one cloud GPU (multi-user edge emulation) | `outputs/exp22_multiuser_lab_replay` |
| `exp23` | HotpotQA, both backends (`exp23_tables.py`) | `outputs/exp11_hotpotqa_*`, `exp13_dream_hotpotqa_*` |

Each experiment from Exp13 on has an `experiments/EXP*_NOTES.md` with its question, setup and how to run it. Folders without `_entropy`, `_clean` or a later tag are earlier runs (older sampler, or GPUs shared with other jobs) kept for reference only.

## Reproducing

```bash
git clone https://github.com/meryyulinda/split-dllm.git
cd split-dllm/dasr1
conda create -n dream python=3.11 -y && conda activate dream
pip install -r requirements_dream.txt nvidia-ml-py pyarrow
git clone https://github.com/maomaocun/dLLM-cache.git ../../dLLM-cache-official
git clone https://github.com/NVlabs/Fast-dLLM.git ../../Fast-dLLM
```

Models and HotpotQA download automatically from Hugging Face. Run everything from `dasr1/`; settings are in `configs/experiment_config.py`. Every `experiments/run_*.sh` runs in the background and waits until its GPUs are idle, for example:

```bash
nohup bash experiments/run_exp11_clean.sh > exp11_clean.log 2>&1 &   # dLLM-Cache prototype, ~3 h
nohup bash experiments/run_exp13.sh > exp13.log 2>&1 &               # Fast-dLLM prototype
nohup bash experiments/run_exp22.sh > exp22.log 2>&1 &               # several users on one cloud GPU
python experiments/exp11c_tables_figures.py                          # tables and figures (no GPU)
```

With `CUDA_VISIBLE_DEVICES=1,2`, GPU 1 is the cloud and GPU 2 the edge. Timing and energy are only valid if no other process is computing on these GPUs; the run scripts record `nvidia-smi pmon` logs to check this.

## Notes

* Dream uses its official GSM8K sampling with dLLM-Cache (entropy order, temperature 0.1, top-p 0.9); at temperature 0 it often produces empty answers. With Fast-dLLM both models decode greedily, as in Fast-dLLM.
* Most latencies are emulated from measured GPU time and bytes; on a real link with fixed throughput and delay (Exp16) the emulation is 3–10% optimistic, and Exp21 runs edge and cloud over the Internet.
* The multi-user results emulate the users' edge devices (each replays the rows it computed alone) and serve users without batching.
* Splitting does not make the prompt private: the boundary activations still carry much of it.
* `requirements_llada.txt` is only needed for the early LLaDA scripts `exp7a`–`exp7c`.
