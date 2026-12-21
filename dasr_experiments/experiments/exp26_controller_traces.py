"""Exp26 Part B: the final DASR framework's link-aware codec choice on uplink traces,
with a real edge GPU (rented RTX 3060) talking to the lab cloud over the Internet.

Run on the EDGE machine from dasr_experiments/ (see run_exp26_edge.sh and EXP26_NOTES.md), with the
DASR cloud server (python -m dasr_framework.cloud, both backends, split after layer 4) reachable at
--cloud through the reverse SSH tunnel:
  python experiments/exp26_controller_traces.py --cloud 127.0.0.1:7000 [--smoke]

What it replaces: Exp18 (Table 5) ran an earlier controller inside one process, with an
A6000 emulating a 3x slower edge, INT8 deltas as the only quantizer and a fixed 20 ms RTT.
Here every answer goes through the framework itself (dasr_framework/edge.py -> dasr_framework/cloud.py):
  * the edge is a real GPU (no slowdown emulation, --slowdown 1);
  * the codec controller is dasr_framework/controller.py: plain INT8, INT4 only if the application
    allows it (allow_int4), chosen once per request after two packets when it shortens the
    bf16 step by more than 10%;
  * the round trip is the real Internet path (plus --extra-delay-ms, default 0);
  * the bottleneck is the trace: a local relay (src/net_relay.py --duplex) between the edge
    client and the tunnel replays the uplink trace (and the matching downlink trace, or the
    uplink trace again, as Exp18 did) starting at the question's offset in the trace.

Traces (as Exp18): step_100_10 (100/10 Mbit/s square wave, 20 s), phone_lte_lab (our phone's
recorded uplink; campus Wi-Fi), tmobile_lte_up and verizon_lte_up (Mahimahi LTE uplinks,
converted by Exp18). Question i starts at offset (13 s * i) mod period, the same for every
policy of that question.

Policies (Request fields of dasr_framework/edge.py):
  bf16             exact tier, reference for "same as bf16"
  int8, int4       plain quantizers at every step
  int8_delta       INT8 deltas (the codec of the old Table 5), for continuity
  auto             the controller, INT8 only (default framework setting)
  auto_int4        the controller with allow_int4
  auto_int4_gamma  + allow_lower_gamma (Fast-dLLM only)
Backends: Fast-dLLM (temperature 0 -> the selector picks it) on every trace; dLLM-Cache
(temperature 0.1, the framework's default adaptive refresh rule) on the faster traces and
fewer questions, because its uplink per answer is ~10x Fast-dLLM's.

Measured per answer: time at the edge (latency_s, from sending the prompt until the answer
is complete), steps, uplink, codec used (per step), gamma-low steps, the controller's
throughput estimate, accuracy, same tokens as bf16 (text), and the edge GPU's energy (NVML:
total-energy counter, or 10-Hz power samples if the counter is not supported), with the
idle power measured at the start.

Output: outputs/exp26_traces_<tag>[_smoke]/ runs.csv, summary.csv, metadata.json, traces/,
relay logs. Re-running the same command resumes (finished answers are kept).

Also used for R1 / R5 (December 2026, see RUNS_DEC12.md):
  trace "direct"  no relay, the plain path to the cloud (edge-time measurements of R1)
  --guard ADDR    the lab's GPU guard (experiments/gpu_guard.py): every answer waits while
                  another job computes on the lab GPUs and is run again if one did during it
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))    # split-dllm/ (dasr_framework)

import pandas as pd  # noqa: E402

from src.net_traces import step_csv, trace_stats  # noqa: E402

EXP18_TRACES = ROOT / "outputs" / "exp18_controller_fastdllm_dream_gsm8k_t256" / "traces"
TRACES = {
    "direct": {"direct": True},
    "step_100_10": {"step": (100, 10, 20)},
    "phone_lte_lab": {"csv": ROOT / "outputs" / "phone_traces" / "lte_lab.csv"},
    "tmobile_lte_up": {"csv": EXP18_TRACES / "tmobile_lte_up.csv",
                       "down_csv": EXP18_TRACES / "tmobile_lte_up_down.csv"},
    "verizon_lte_up": {"csv": EXP18_TRACES / "verizon_lte_up.csv",
                       "down_csv": EXP18_TRACES / "verizon_lte_up_down.csv"},
}
POLICIES = {
    "bf16": dict(codec="bf16"),
    "int8": dict(codec="int8"),
    "int4": dict(codec="int4"),
    "int8_delta": dict(codec="int8_delta"),
    "auto": dict(codec="auto"),
    "auto_int4": dict(codec="auto", allow_int4=True),
    "auto_int4_gamma": dict(codec="auto", allow_int4=True, allow_lower_gamma=True),
}
FASTDLLM_POLICIES = ["bf16", "int8", "int4", "int8_delta", "auto", "auto_int4", "auto_int4_gamma"]
DLLM_POLICIES = ["bf16", "int8", "int4", "auto", "auto_int4"]
OFFSET_STEP_S = 13.0


# ------------------------------------------------------------------ edge GPU energy
class EdgeEnergy:
    """Energy of the edge GPU (cuda:0 of this process) from NVML: the total-energy counter
    if the GPU supports it, otherwise a 10-Hz power sampler integrated over time."""

    def __init__(self, device_index=0):
        self.ok, self.mode, self.nv, self.h = False, None, None, None
        try:
            import pynvml
            import torch
            pynvml.nvmlInit()
            self.nv = pynvml
            uuid = str(torch.cuda.get_device_properties(device_index).uuid)
            try:
                self.h = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
            except Exception:
                vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
                self.h = pynvml.nvmlDeviceGetHandleByIndex(int(vis[device_index]) if vis else device_index)
        except Exception as exc:  # pragma: no cover - depends on the machine
            print(f"[energy] NVML unavailable ({exc!r}); energy columns stay empty "
                  f"(pip install nvidia-ml-py)", flush=True)
            return
        try:
            self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.mode = "counter"
        except Exception:
            self.mode = "sampled"
        self.ok = True
        self._acc_j, self._last = 0.0, None
        self._lock = threading.Lock()
        if self.mode == "sampled":
            threading.Thread(target=self._sample, daemon=True).start()
        print(f"[energy] edge GPU energy from NVML ({self.mode})", flush=True)

    def _sample(self):
        while True:
            try:
                w = self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3
            except Exception:
                w = None
            now = time.perf_counter()
            with self._lock:
                if self._last is not None and w is not None:
                    self._acc_j += w * (now - self._last)
                self._last = now
            time.sleep(0.1)

    def read_j(self):
        if not self.ok:
            return None
        if self.mode == "counter":
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1e3
        with self._lock:
            return self._acc_j

    def power_w(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3

    def idle_w(self, seconds=20.0, settle_max_s=180.0):
        """Idle power with the models loaded. A GPU keeps drawing more for a while after it
        computed, so this first waits until the power reading has settled (spread under 1.5 W
        over 10 s, at most settle_max_s), then averages the energy over `seconds`."""
        if not self.ok:
            return None
        win, t_start = [], time.perf_counter()
        while time.perf_counter() - t_start < settle_max_s:
            win = (win + [self.power_w()])[-10:]
            if len(win) == 10 and max(win) - min(win) < 1.5:
                break
            time.sleep(1.0)
        self.settled_s = time.perf_counter() - t_start
        e0, t0 = self.read_j(), time.perf_counter()
        time.sleep(seconds)
        return (self.read_j() - e0) / (time.perf_counter() - t0)


# ------------------------------------------------------------------ link emulation
def prepare_traces(names, out):
    res = {}
    for name in names:
        t = TRACES[name]
        if t.get("direct"):
            res[name] = {"name": name, "direct": True, "mean_mbps": float("nan"), "period_s": 1.0}
            continue
        if "step" in t:
            hi, lo, period = t["step"]
            up = step_csv(out / "traces" / f"{name}.csv", hi, lo, period)
        else:
            up = Path(t["csv"])
        if not up.is_file():
            raise FileNotFoundError(f"trace {name}: {up} not found (it is in the repo; pull it)")
        down = Path(t["down_csv"]) if t.get("down_csv") else up     # as Exp18: else the uplink trace
        res[name] = {"name": name, "csv": str(up), "down_csv": str(down), **trace_stats(up)}
    return res


def start_relay(cloud, trace, offset, extra_delay_ms, log_path):
    cmd = [sys.executable, "-m", "src.net_relay", "--duplex", "--listen", "127.0.0.1:0",
           "--target", cloud, "--trace", trace["csv"], "--down-trace", trace["down_csv"],
           "--trace-offset", f"{offset:.3f}", "--delay-ms", f"{extra_delay_ms / 2:.3f}", "--verbose"]
    log = open(log_path, "a")
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=log, text=True)
    line = p.stdout.readline().strip()
    if not line.startswith("PORT "):
        p.kill()
        raise RuntimeError(f"relay did not start: {line!r} (see {log_path})")
    return p, int(line.split()[1]), log


def stop_relay(p, log):
    p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
    log.close()


# ------------------------------------------------------------------ main
def summarize(df):
    if df.empty:
        return df
    d = df.copy()
    for c in ("ok", "same_as_bf16"):
        d[c] = d[c].map(lambda v: str(v).strip().lower() == "true")
    bf = d[d.policy == "bf16"].set_index(["backend", "trace", "case_id"])["latency_s"]
    key = list(zip(d.backend, d.trace, d.case_id))
    d["speedup_vs_bf16"] = [bf.get(k, float("nan")) for k in key] / d["latency_s"]
    out = d.groupby(["backend", "trace", "policy"], sort=False).agg(
        runs=("case_id", "size"), acc=("ok", "mean"), same_as_bf16=("same_as_bf16", "sum"),
        latency_s=("latency_s", "mean"), speedup_vs_bf16=("speedup_vs_bf16", "mean"),
        steps=("steps", "mean"), up_mb=("up_mb", "mean"),
        share_bf16=("share_bf16", "mean"), share_int8=("share_int8", "mean"),
        share_int4=("share_int4", "mean"), share_int8_delta=("share_int8_delta", "mean"),
        gamma_low_steps=("gamma_low_steps", "mean"), rtt_ms=("rtt_ms", "mean"),
        ctl_mbps=("ctl_throughput_mbps", "mean"), edge_energy_j=("edge_energy_j", "mean"),
        edge_energy_above_idle_j=("edge_energy_above_idle_j", "mean"),
        trace_mean_mbps=("trace_mean_mbps", "first"),
    ).reset_index()
    chosen = (d[d.policy.str.startswith("auto")].groupby(["backend", "trace", "policy"])["ctl_codec"]
              .apply(lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())))
    out["auto_choice"] = [chosen.get((b, t, p), "") for b, t, p in zip(out.backend, out.trace, out.policy)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cloud", default="127.0.0.1:7000", help="DASR cloud (through the tunnel)")
    ap.add_argument("--tag", default="vast_3060")
    ap.add_argument("--n", type=int, default=10, help="questions per trace (Fast-dLLM)")
    ap.add_argument("--traces", default="step_100_10,phone_lte_lab,tmobile_lte_up,verizon_lte_up")
    ap.add_argument("--dllm-traces", default="step_100_10,phone_lte_lab")
    ap.add_argument("--dllm-n", type=int, default=5, help="questions per trace (dLLM-Cache)")
    ap.add_argument("--fastdllm-policies", default=",".join(FASTDLLM_POLICIES))
    ap.add_argument("--dllm-policies", default=",".join(DLLM_POLICIES))
    ap.add_argument("--refresh", default="adaptive", choices=["adaptive", "official"],
                    help="dLLM-Cache refresh schedule (framework default: adaptive)")
    ap.add_argument("--extra-delay-ms", type=float, default=0.0,
                    help="added round-trip delay on top of the real path (default 0)")
    ap.add_argument("--slowdown", type=float, default=1.0, help="1 = the real edge GPU")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--split", type=int, default=4)
    ap.add_argument("--idle-seconds", type=float, default=20.0)
    ap.add_argument("--guard", default=None,
                    help="lab GPU guard host:port (experiments/gpu_guard.py); none = unguarded")
    ap.add_argument("--smoke", action="store_true",
                    help="1 question on step_100_10 and verizon_lte_up (Fast-dLLM, all policies) "
                         "and on step_100_10 (dLLM-Cache, bf16 and auto)")
    a = ap.parse_args(argv)

    if a.smoke:
        a.traces, a.n = "step_100_10,verizon_lte_up", 1
        a.dllm_traces, a.dllm_n, a.dllm_policies = "step_100_10", 1, "bf16,auto"
        a.tag = f"{a.tag}_smoke"
    out = ROOT / "outputs" / f"exp26_traces_{a.tag}"
    (out / "relay_logs").mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from dasr_framework.edge import DASREdge, Request
    from exp10d_gsm8k_refresh import gsm8k_score, load_cases

    plan = []   # (backend, trace, n, policies)
    ft = [t for t in a.traces.split(",") if t]
    dt = [t for t in a.dllm_traces.split(",") if t]
    fp = [p for p in a.fastdllm_policies.split(",") if p]
    dp = [p for p in a.dllm_policies.split(",") if p]
    for p in fp + dp:
        if p not in POLICIES:
            raise ValueError(f"unknown policy {p!r}; choose from {sorted(POLICIES)}")
    if "auto_int4_gamma" in dp:
        raise ValueError("auto_int4_gamma is for Fast-dLLM only")
    for lst in (fp, dp):
        if lst and lst[0] != "bf16":
            raise ValueError("bf16 must be the first policy (reference for same_as_bf16)")
    plan += [("fastdllm", t, a.n, fp) for t in ft] if fp else []
    plan += [("dllm_cache", t, a.dllm_n, dp) for t in dt] if dp else []
    backends = sorted({b for b, *_ in plan})
    traces = prepare_traces(sorted({t for _, t, *_ in plan}), out)
    cases = load_cases(n=max(n for _, _, n, _ in plan), start=0)

    runs = []
    if (out / "runs.csv").is_file():
        runs = pd.read_csv(out / "runs.csv").to_dict("records")
    done = {(r["backend"], r["trace"], r["case_id"], r["policy"]) for r in runs}
    if done:
        print(f"resume: {len(done)} answers kept", flush=True)

    print(f"Exp26 Part B | cloud {a.cloud} | backends {backends} | split {a.split} | "
          f"edge {torch.cuda.get_device_name(0)} | slowdown {a.slowdown:g}", flush=True)
    edge = DASREdge(a.cloud, split=a.split, backends=tuple(backends), device="cuda:0",
                    slowdown=a.slowdown)
    from gpu_guard import GuardClient
    guard = GuardClient(a.guard, log=lambda m: print(m, flush=True)) if a.guard else None
    redone = 0
    energy = EdgeEnergy(0)

    # warm-up over the direct tunnel (kernels, caches); not recorded
    edge.connect()
    print(f"direct path RTT {edge.rtt_ms:.1f} ms", flush=True)
    for b in backends:
        edge.generate(Request(cases[0]["prompt"], codec="bf16", max_new_tokens=a.max_new_tokens,
                              temperature=0.1 if b == "dllm_cache" else 0.0, refresh=a.refresh))
    edge.close()
    print("warm-up done", flush=True)
    # idle power after the warm-up, with the models loaded, as during the answers
    idle_w = energy.idle_w(a.idle_seconds) if energy.ok else None
    if idle_w is not None:
        print(f"edge GPU idle power {idle_w:.1f} W (settled after {energy.settled_s:.0f} s)", flush=True)

    def request(backend, case, policy):
        kw = dict(POLICIES[policy])
        if backend == "dllm_cache":
            kw.update(temperature=0.1, refresh=a.refresh)
        return Request(case["prompt"], case_id=case["case_id"], max_new_tokens=a.max_new_tokens, **kw)

    for backend, tname, n, pols in plan:
        tr = traces[tname]
        print(f"\n=== {backend} | trace {tname}: mean {tr['mean_mbps']:.1f} Mbit/s, period "
              f"{tr['period_s']:.0f} s | {n} questions | {pols}  ({time.strftime('%F %T')})", flush=True)
        for i, case in enumerate(cases[:n]):
            offset = (i * OFFSET_STEP_S) % tr["period_s"]
            ref_text = next((r["text"] for r in runs if (r["backend"], r["trace"], r["case_id"], r["policy"])
                             == (backend, tname, case["case_id"], "bf16")), None)
            for policy in pols:
                if (backend, tname, case["case_id"], policy) in done:
                    continue
                while True:
                    c0 = guard.wait_clean() if guard else None
                    if tr.get("direct"):
                        proc = log = None
                        addr = a.cloud
                    else:
                        proc, port, log = start_relay(a.cloud, tr, offset, a.extra_delay_ms,
                                                      out / "relay_logs" / f"{backend}_{tname}.log")
                        addr = f"127.0.0.1:{port}"
                    e = copy.copy(edge)
                    e.addr, e.sock, e.rtt_ms = addr, None, None
                    try:
                        started = time.strftime("%F %T")
                        e0 = energy.read_j()
                        t0 = time.perf_counter()
                        res = e.generate(request(backend, case, policy))
                        wall = time.perf_counter() - t0
                        e1 = energy.read_j()
                    finally:
                        e.close()
                        if proc is not None:
                            stop_relay(proc, log)
                    if guard is None or guard.still_clean(c0):
                        break
                    redone += 1
                    print(f"  {case['case_id']} {policy}: another job computed on the lab GPUs "
                          f"during this answer; running it again", flush=True)
                if policy == "bf16":
                    ref_text = res["text"]
                score = gsm8k_score(case, res["text"])
                steps_by = res.get("codec_steps") or {}
                total = max(sum(steps_by.values()), 1)
                ctl = res.get("controller") or {}
                ej = (e1 - e0) if (e0 is not None and e1 is not None) else None
                row = {
                    "backend": backend, "trace": tname, "case_id": case["case_id"], "policy": policy,
                    "trace_offset_s": offset, "trace_mean_mbps": tr["mean_mbps"],
                    "rtt_ms": res.get("rtt_ms"), "latency_s": res["latency_s"], "wall_s": wall,
                    "steps": res["steps"], "up_mb": res["up_mb"], "edge_s": res["edge_s"],
                    "cloud_s": res.get("cloud_s"),
                    "share_bf16": steps_by.get("bf16", 0) / total,
                    "share_int8": steps_by.get("int8", 0) / total,
                    "share_int4": steps_by.get("int4", 0) / total,
                    "share_int8_delta": steps_by.get("int8_delta", 0) / total,
                    "codec_steps": json.dumps(steps_by),
                    "gamma_low_steps": res.get("gamma_low_steps", 0),
                    "ctl_codec": ctl.get("codec"), "ctl_throughput_mbps": ctl.get("throughput_mbps"),
                    "ctl_compute_ms": ctl.get("compute_ms"),
                    "edge_energy_j": ej,
                    "edge_energy_above_idle_j": (ej - idle_w * wall) if (ej is not None and idle_w) else None,
                    "edge_idle_w": idle_w,
                    "text": res["text"], "extracted": score.get("extracted"), "ok": bool(score["ok"]),
                    "same_as_bf16": (res["text"] == ref_text) if ref_text is not None else None,
                    "started": started, "finished": time.strftime("%F %T"), "split": a.split,
                    "guarded": bool(guard),
                }
                runs.append(row)
                done.add((backend, tname, case["case_id"], policy))
                pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
                print(f"  {case['case_id']} {policy:<16s} ok={row['ok']!s:<5} same={row['same_as_bf16']!s:<5} "
                      f"steps={row['steps']:4d} up={row['up_mb']:7.1f} MB codec={row['ctl_codec'] or policy} "
                      f"gamma-low={row['gamma_low_steps']:3d} time={row['latency_s']:7.1f} s "
                      f"rtt={row['rtt_ms'] or 0:.0f} ms energy={ej if ej is not None else float('nan'):.0f} J",
                      flush=True)

    summary = summarize(pd.DataFrame(runs))
    summary.to_csv(out / "summary.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "experiment": "Exp26 Part B: final DASR framework, codec controller on uplink traces, real edge",
        "cloud": a.cloud, "split_layer_1based": a.split, "new_tokens": a.max_new_tokens,
        "plan": [{"backend": b, "trace": t, "n": n, "policies": p} for b, t, n, p in plan],
        "traces": traces, "trace_offset_step_s": OFFSET_STEP_S,
        "extra_delay_ms": a.extra_delay_ms, "edge_slowdown": a.slowdown,
        "dllm_refresh": a.refresh, "controller": "dasr_framework/controller.py EdgeCodecController "
        "(per_request, lam 0.10, warmup 2, net_share 0.5)",
        "edge_gpu": torch.cuda.get_device_name(0), "edge_idle_w": idle_w,
        "energy_mode": energy.mode, "torch": torch.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
        "smoke": a.smoke, "guard": a.guard, "answers_redone_after_guard": redone,
    }, indent=2, default=str))
    print(f"\nExp26 Part B done. Output: {out}", flush=True)
    if not summary.empty:
        cols = ["backend", "trace", "policy", "runs", "acc", "same_as_bf16", "latency_s",
                "speedup_vs_bf16", "up_mb", "auto_choice", "edge_energy_j"]
        print(summary[cols].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
