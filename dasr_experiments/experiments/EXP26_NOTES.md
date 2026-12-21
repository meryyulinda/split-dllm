# Exp26: the final DASR framework on a real edge

## Why
Every networked experiment so far ran an earlier version of a piece of DASR:
- Exp18 (Table 5) used the research controller (`src/net_controller.py`): INT8 deltas only, no
  INT4, an A6000 emulating a 3x slower edge, a fixed 20 ms RTT.
- Exp16 and Exp21 sent bf16 and INT8 deltas, not the plain INT8/INT4 the paper recommends.

The framework the paper describes (`dasr/`: `edge.py`, `cloud.py`, `controller.py`, `codecs.py`)
has only a smoke test, which was never run.

Exp26 runs the framework itself, with a real edge GPU (a rented RTX 3060), over the Internet to
the lab cloud:
- **Part A** (`dasr_smoke.py`, about 20 min): checks that each piece works across two machines.
- **Part B** (`exp26_controller_traces.py`, about 4 h): replaces Table 5.

## What the framework does (and Part B measures)
- **Backend selector:** Fast-dLLM for greedy requests; dLLM-Cache when the request samples
  (temperature > 0) or needs the model's official decoding.
- **dLLM-Cache refresh:** the adaptive rule by default (`Request.refresh="adaptive"`).
- **Codec controller** (`dasr_framework/controller.py`): bf16 for the first two steps. After that, the
  allowed quantizer with the shortest predicted step: plain INT8, or INT4 only with
  `allow_int4`. It is used for the rest of the request if it shortens the bf16 step by more
  than 10%.
- **Threshold:** gamma 0.7 at steps where the link takes more than half the step time, only
  with `allow_lower_gamma`.

### Part B policies
Fast-dLLM, 10 GSM8K questions per trace:

| Policy | Codec |
|---|---|
| `bf16` | bf16 (exact; reference) |
| `int8`, `int4` | plain, every step |
| `int8_delta` | INT8 deltas (the old Table 5 codec) |
| `auto` | controller, INT8 only (framework default) |
| `auto_int4` | controller, INT4 allowed |
| `auto_int4_gamma` | + lower gamma allowed |

- **Traces** (as Exp18): `step_100_10`, `phone_lte_lab` (Wi-Fi), `tmobile_lte_up`,
  `verizon_lte_up`. Question i starts 13 s × i into the trace for every policy.
- **dLLM-Cache:** `bf16`, `int8`, `int4`, `auto` and `auto_int4`, 5 questions, on the two
  faster traces. On LTE its ~480 MB per answer would take about 10 minutes.
- **Link:** the bottleneck is a relay on the edge machine (`src/net_relay.py --duplex`, with
  uplink and downlink traces). The round trip is the real Internet path; no delay is added.

`summary.csv` reports, per backend, trace and policy:
- time per answer and speed-up over bf16;
- accuracy and answers identical to bf16;
- uplink and steps;
- the share of steps sent in each codec, and which codec `auto` chose;
- the RTT and the edge GPU's energy per answer (total, and above idle).

## Steps
1. **Rent** one RTX 3060 (12 GB) close to Taiwan (Taiwan, Japan, Korea, Hong Kong), SSH launch
   mode, PyTorch 2.5 image, at least 40 GB disk. On it:
   ```
   curl -O https://raw.githubusercontent.com/meryyulinda/split-dllm/main/dasr_experiments/experiments/setup_exp26_edge.sh
   bash setup_exp26_edge.sh
   ```
2. **Lab server, from dasr_experiments/:** start the cloud. It waits for an idle GPU (default GPU 1).
   ```
   nohup bash experiments/run_exp26_cloud.sh > exp26_cloud.log 2>&1 &
   ```
   Once `exp26_cloud.log` says `listening`, open the tunnel from the lab. Port and address come
   from Vast's Connect button.
   ```
   nohup ssh -i ~/.ssh/id_ed25519_meryvast -p <PORT> root@<ADDRESS> -N -o ServerAliveInterval=30 \
     -o ExitOnForwardFailure=yes -R 7000:127.0.0.1:7000 > exp26_tunnel.log 2>&1 &
   ```
3. **Rented machine:** smoke test first (about 30 min).
   ```
   cd ~/work/split-dllm/dasr_experiments
   SMOKE=1 nohup bash experiments/run_exp26_edge.sh > exp26_edge_smoke.log 2>&1 &
   ```
   - Check `outputs/dasr_smoke_exp26_vast_3060_smoke/report.json`. The PASS lines are
     `selector`, `plain_codecs`, `auto_slow`, `auto_slow_int4`, `gamma_opt_in` and `concurrent`.
     `exact_*` and `dllm_adaptive` are INFO, because a 3060 rounds differently from the
     references' A6000.
   - Also check the end of `exp26_edge_smoke.log` (Part B, 1 question).
4. **Full run** (about 4–5 h):
   ```
   nohup bash experiments/run_exp26_edge.sh > exp26_edge.log 2>&1 &
   ```
   On the lab, the watcher copies the results back and destroys the instance when the log says
   `EXP26 ALL DONE`:
   ```
   PORT=<PORT> ADDR=<ADDRESS> ID=<INSTANCE ID> nohup bash experiments/vast_exp26_finish.sh > vast_exp26_finish.log 2>&1 &
   ```
   - For the smoke run alone, use `LOGFILE=exp26_edge_smoke.log KEEP=1`, which copies without
     destroying.
5. **Afterwards:** stop the cloud and the tunnel on the lab, then push
   `outputs/exp26_traces_vast_3060/` and `outputs/dasr_smoke_exp26_vast_3060/`.
   ```
   pkill -f "dasr_framework.cloud --split 4 --port 7000"; pkill -f "R 7000:127.0.0.1:7000"
   ```

If the tunnel drops, re-open it and run the same edge command again. Part B resumes from
`runs.csv`; Part A reruns (it is short).

## Security
- The cloud listens on 127.0.0.1 only. The lab opens the tunnel outward with your own key
  (`id_ed25519_meryvast`).
- Nothing on the lab is exposed to the internet, and no key goes onto the rented machine.
