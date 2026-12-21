# December 2026 runs: one real deployment, Table 5, Fig. 3

Decision after the runs: every emulated latency keeps the edge slowdown s = 3, so the Ref run
and the measured factor were dropped. Fig. 3 (R2) uses s = 3 and the standard link.

Labels: **[LAB]** lab server, **[A6000]** rented cloud machine,
**[3060]** rented edge. ssh lines stand alone. Placeholders: `<A_ADDR> <A_PORT>` = the A6000's
*direct* ssh address and port, `<E_ADDR> <E_PORT>` = the 3060's, `<A_ID> <E_ID>` = instance IDs.

| Run | What | Where | Time |
|---|---|---|---|
| T3b | HumanEval: Fast-dLLM gamma 0.8, dLLM-Cache demo schedule (Kp=100, Kr=7) | lab, any GPU with 17 GB free | ~2 h |
| Drift | Dream layer-by-layer drift, 5 GSM8K problems, 256 steps | lab (same script) | ~20 min |
| L1 | released runtime = prototype, 10 GSM8K problems | lab (same script, L1=1), 28 GB free | ~40 min |
| R1 | edge timing, 10 GSM8K, bf16, both backends, split 4 and 20 | 3060 -> A6000 | ~1 h |
| R5 | Table 5: controller on Step / Wi-Fi / T-Mobile, both backends, 10 problems | 3060 -> A6000 | ~8 h |
| R2 | Fig. 3: Exp22, Fast-dLLM and dLLM-Cache, s = 3, standard link (100 Mbit/s, 20 ms) | A6000 alone, after the 3060 | ~4 h |

Lab runs need no quiet GPU (accuracy and answers only). Everything timed runs on the rented
machines, which nobody else uses.

What is recorded besides the answers: edge/cloud/network time per answer, steps, bytes, codec per
step, round trip, edge energy (NVML counter) and energy above idle, idle power; per machine
`outputs/env_*.txt` (GPU, driver, power limit, clocks, CPU, packages, commits),
`outputs/gpu_monitor_*.csv` (power, clocks, temperature, use every 5 s),
`outputs/link_probe_3060.csv` (round trip, uplink, downlink before R1, after R1, after R5).

## Before anything: keep the first 3060's results apart [LAB]
The new 3060 writes folders with the same names; the old ones go to outputs/first_3060/:
```
cd /mnt/mydisk/mery-splitdllm/split-dllm/dasr_experiments && mkdir -p outputs/first_3060
git mv outputs/exp26_traces_r1_3060_* outputs/exp26_traces_r5_3060 outputs/first_3060/
git commit -m "First 3060 results archived" && git push
```

## Lab (any time, free)
Answers only, so other jobs computing on the same GPU do not matter; each step waits until a GPU
has enough free memory (17 GB, 28 GB for L1), retries after a crash or out-of-memory, and keeps
finished problems. If the script itself is stopped, run the same command again.
```
cd /mnt/mydisk/mery-splitdllm/split-dllm/dasr_experiments
SMOKE=1 bash experiments/run_lab_extras.sh > lab_extras_smoke.log 2>&1; grep -E "^20|reference|L1" lab_extras_smoke.log | tail -15
L1=1 nohup bash experiments/run_lab_extras.sh > lab_extras.log 2>&1 &
```
(`GPU=2` restricts it to one GPU; default is the GPU with the most free memory.)

## Rented machines
1. Rent (PyTorch template, Python <= 3.12):
   - A6000 48 GB, >= 50 GB disk, **direct ssh port** (open ports), price <= about $0.55/h;
   - RTX 3060 12 GB, >= 40 GB disk, upload <= $10/TB, about $0.10/h;
   - in different places, so that the link between them is a real Internet path (RQ2 of the paper).
2. [LAB] two terminals, one per machine:
   `ssh -i ~/.ssh/id_ed25519_meryvast -p <A_PORT> root@<A_ADDR>`
   `ssh -i ~/.ssh/id_ed25519_meryvast -p <E_PORT> root@<E_ADDR>`
3. Setup (~25 min each, in parallel):
   [A6000] `curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_dasr_machine.sh && ROLE=cloud bash setup_dasr_machine.sh 2>&1 | tee setup.log`
   [3060]  `curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_dasr_machine.sh && ROLE=edge bash setup_dasr_machine.sh 2>&1 | tee setup.log`
4. Tunnel key: the 3060 makes a key that opens only the A6000. [LAB]:
   ```
   ssh -i ~/.ssh/id_ed25519_meryvast -p <E_PORT> root@<E_ADDR> "bash ~/work/split-dllm/dasr_experiments/experiments/tunnel_to_cloud.sh key" | ssh -i ~/.ssh/id_ed25519_meryvast -p <A_PORT> root@<A_ADDR> "cat >> ~/.ssh/authorized_keys"
   ```
5. [A6000] cloud smoke (~30 min; ends with the two clouds running for the 3060):
   ```
   source ~/dasr_env.sh; cd ~/work/split-dllm/dasr_experiments
   SMOKE=1 bash experiments/run_cloud_queue.sh > cloud_smoke.log 2>&1
   grep -E "PROBLEM|OK |FAIL|CHECK|R2:|listening|SMOKE DONE" cloud_smoke.log
   ```
6. [3060] tunnel, then the edge smoke (~35 min) once step 5 is done:
   ```
   source ~/dasr_env.sh; cd ~/work/split-dllm/dasr_experiments
   CLOUD_ADDR=<A_ADDR> CLOUD_SSH_PORT=<A_PORT> nohup bash experiments/tunnel_to_cloud.sh > tunnel.log 2>&1 &
   SMOKE=1 CLOUD_ADDR=<A_ADDR> CLOUD_SSH_PORT=<A_PORT> bash experiments/run_r1r5.sh > r1r5_smoke.log 2>&1
   grep -E "python|Dream snapshot|power limit|reachable|link probe|idle power|OK |FAIL|CHECK|Traceback" r1r5_smoke.log
   ```
   Check every number before step 7 (edge ms/step, energy, idle power, link probe).
7. Start both (the A6000 queue waits for the 3060):
   [A6000] `nohup bash experiments/run_cloud_queue.sh > cloud_queue.log 2>&1 &`
   [3060]  `CLOUD_ADDR=<A_ADDR> CLOUD_SSH_PORT=<A_PORT> nohup bash experiments/run_r1r5.sh > r1r5_edge.log 2>&1 &`
8. [LAB] watcher (copies every 20 min, every 5 min when credit is low; hurries and destroys both
   when credit runs out; destroys each machine only after verifying its copy here):
   ```
   cd /mnt/mydisk/mery-splitdllm/split-dllm/dasr_experiments
   EDGE_ID=<E_ID> EDGE_ADDR=<E_ADDR> EDGE_PORT=<E_PORT> CLOUD_ID=<A_ID> CLOUD_ADDR=<A_ADDR> CLOUD_PORT=<A_PORT> \
     nohup bash experiments/vast_watch_dec12.sh > vast_watch_dec12.log 2>&1 &
   tail -5 vast_watch_dec12.log
   ```
   The watcher also records both machines (instance, machine and host ID, GPU, location, price) in
   `outputs/rented_machines_dec12.csv` (no addresses) and the full record in `vast_logs/`.
   Anything stopped can be restarted with the same command: the 3060 run and the A6000 queue keep
   finished answers, and a restarted watcher picks up whichever machines still exist.
9. [LAB] afterwards: `git add outputs && git commit -m "Dec 2026 runs" && git push` (not vast_logs/).

Progress: [3060] `tail -2 r1r5_edge.log`; [A6000] `tail -3 cloud_queue.log`; [LAB] `tail -3 vast_watch_dec12.log`.
