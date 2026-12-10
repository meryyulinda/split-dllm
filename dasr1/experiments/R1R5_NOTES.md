# R1, R5, R2, T3, L1 (December 2026): one real deployment, measured edge factors

Why: the paper's edge factor (x3) was assumed, the two real deployments (Korea, North America)
used other software than the lab, and some tables lacked a backend. These runs replace them
with ONE real deployment, a rented RTX 3060 edge talking to the lab's A6000 cloud.

| Run | What | Where |
|---|---|---|
| R1 | edge factor: 3060 vs lab A6000 edge, same runtime and PyTorch, 10 GSM8K questions, bf16, both backends, split 4 and 20, with energy | 3060 + lab (GPU 1 cloud, GPU 2 reference edge) |
| R5 | Table 5: codec controller, traces step_100_10 / phone_lte_lab / tmobile_lte_up, 10 questions, Fast-dLLM (6 policies) and dLLM-Cache (5 policies) | 3060 -> lab cloud |
| R2 | Fig. 3: multi-user (Exp22) with R1's factors and the measured 3060-lab link | lab GPUs 1, 2 |
| T3 | Table 3, Fast-dLLM half: gamma sweep on 100 GSM8K, Dream and LLaDA, accuracy only | lab GPU 0 |
| L1 | released runtime = prototype, on 10 questions instead of 2 | lab, after the timing runs |

Timing runs on the lab are protected by `experiments/gpu_guard.py`: another job that only holds
memory is ignored; one that computes on GPU 1 or 2 pauses every run, and the answer or block
it overlapped is run again. Events: `outputs/gpu_guard/events.csv`.

## Order (label = where to run; ssh lines alone)
1. [LAB] guard and the two clouds (split 4 on 7000, split 20 on 7002), from dasr1/:
   ```
   nohup python experiments/gpu_guard.py serve --gpus 1,2 > gpu_guard.log 2>&1 &
   SKIP_IDLE_CHECK=1 GPU=1 SPLIT=4 PORT=7000 nohup bash experiments/run_exp26_cloud.sh > cloud_k4.log 2>&1 &
   SKIP_IDLE_CHECK=1 GPU=1 SPLIT=20 PORT=7002 nohup bash experiments/run_exp26_cloud.sh > cloud_k20.log 2>&1 &
   ```
   wait until both logs say `listening`; `python experiments/gpu_guard.py status` -> `CLEAN 0`.
2. [LAB] R1 reference edge on GPU 2: smoke, then full (~1 h):
   ```
   WHO=lab_a6000 PARTS=r1 CUDA_VISIBLE_DEVICES=2 SMOKE=1 bash experiments/run_r1r5.sh > r1_lab_smoke.log 2>&1
   WHO=lab_a6000 PARTS=r1 CUDA_VISIBLE_DEVICES=2 nohup bash experiments/run_r1r5.sh > r1_lab.log 2>&1 &
   ```
3. Rent the 3060 (Asia, PyTorch 2.5 template / Python <= 3.12, >= 40 GB disk, >= 32 GB RAM, upload <= $10/TB).
4. [LAB] `ssh -i ~/.ssh/id_ed25519_meryvast -p <PORT> root@<ADDR>`
5. [3060] setup (~20 min): `curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr1/experiments/setup_r1r5_edge.sh && bash setup_r1r5_edge.sh 2>&1 | tee setup.log`
6. [LAB] reverse tunnel, reopened if it drops (only after step 2 has finished):
   ```
   ( while true; do ssh -i ~/.ssh/id_ed25519_meryvast -p <PORT> root@<ADDR> -N -o ServerAliveInterval=30 \
       -o ExitOnForwardFailure=yes -R 7000:127.0.0.1:7000 -R 7002:127.0.0.1:7002 -R 7001:127.0.0.1:7001; \
       sleep 10; done ) > r1r5_tunnel.log 2>&1 &
   ```
7. [3060] smoke (~20 min), then full (~8 h + pauses); `source ~/dasr_env.sh` first (Python 3.10 venv, offline model):
   ```
   source ~/dasr_env.sh; cd ~/work/split-dllm/dasr1
   SMOKE=1 bash experiments/run_r1r5.sh > r1r5_smoke.log 2>&1; grep -E "OK |FAIL|CHECK" r1r5_smoke.log
   nohup bash experiments/run_r1r5.sh > r1r5_edge.log 2>&1 &
   ```
8. [LAB] watcher (copies every 20 min; destroys on finish or low credit):
   `PORT=<PORT> ADDR=<ADDR> ID=<ID> nohup bash experiments/vast_r1r5_watch.sh > vast_r1r5_watch.log 2>&1 &`
9. [LAB] afterwards: stop the tunnel loop and the clouds
   (`pkill -f "R 7000:127.0.0.1:7000"; pkill -f "dasr_framework.cloud"`), then
   `python experiments/r1_factor.py`; it prints the R2 settings. R2 (guard still running):
   ```
   export GUARD=127.0.0.1:7001 TAG=lab_replay_r1 LINKS="paper:100:20 measured:<Mbit/s>:<ms>"
   ( CONFIGS="cloud_only:0" bash experiments/run_exp22.sh; \
     CONFIGS="split4:4" SLOWDOWN=<f4> bash experiments/run_exp22.sh; \
     CONFIGS="split20:20" SLOWDOWN=<f20> bash experiments/run_exp22.sh ) > exp22_r1.log 2>&1 &
   ```
10. [LAB] T3 any time on GPU 0 (`GPU=0 nohup bash experiments/run_t3_lab.sh > t3.log 2>&1 &`);
    L1 only when no timing run is active (it uses a GPU the guard trusts):
    `SKIP_IDLE_CHECK=1 GPU=2 PORT=7100 N=10 TAG=n10 nohup bash experiments/run_dasr_smoke.sh > dasr_smoke_n10.log 2>&1 &`

Outputs: `outputs/exp26_traces_r1_{3060,lab_a6000}_{k4,k20_fast,k20_dllm}/`,
`outputs/exp26_traces_r5_3060/`, `outputs/r1_factor.csv`, `outputs/exp22_multiuser_lab_replay_r1/`,
`outputs/exp20_breadth_fastdllm_{dream_gamma,llada}/`, `outputs/dasr_smoke_n10/`.
Do not commit `vast_logs/` (it holds IPs).
