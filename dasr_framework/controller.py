"""The edge's link-aware choices of the DASR framework: codec per request, optional gamma.

The edge measures its link at every step from its own clock (no shared clock needed):
  cycle  = time from sending a ROWS packet to receiving the next STEP
  cloud  = the cloud's time for that step (layers + sampler), sent in the STEP header
  link   = cycle - cloud = uplink transfer + one round trip (+ the tiny downlink)
  throughput  B = bytes / (link - RTT - host_ms)   (EWMA), RTT from a ping at connect
  compute     c = edge time (incl. a slower-edge emulation) + cloud time   (EWMA)
Estimated step time with codec x:  t(x) = c + RTT + V(x) / B,  V from dasr_framework.codecs.

Codec (src/net_controller.py's rule, Exp18; paper Section "Boundary Codecs"):
  bf16 until the edge has `warmup` measurements; then the codec x among the allowed
  quantizers (int8, and int4 if allow_int4) with the smallest t(x), but only if it
  shortens the bf16 step by more than lam (10%). mode "per_request" (default; Exp18:
  enough) keeps that choice for the rest of the request, "per_step" re-decides.
Gamma (Fast-dLLM, opt-in: allow_lower_gamma): the edge asks for the lower threshold
  (0.7) at every step at which the link takes more than net_share of the step time,
  (RTT + V/B) / t > net_share. Opt-in because a lower threshold can cost accuracy on
  some tasks (HumanEval: -12 points, Exp20).
"""
from __future__ import annotations

from dasr_framework.codecs import payload_bytes


class EdgeCodecController:
    def __init__(self, rtt_ms, mode="per_request", lam=0.10, allow_int4=False,
                 allow_lower_gamma=False, net_share=0.5, alpha=0.3, warmup=2, host_ms=1.0):
        if mode not in {"per_request", "per_step"}:
            raise ValueError(f"mode={mode!r}")
        self.rtt_ms, self.mode, self.lam = float(rtt_ms), mode, float(lam)
        self.allowed = ["int8"] + (["int4"] if allow_int4 else [])
        self.allow_lower_gamma, self.net_share = bool(allow_lower_gamma), float(net_share)
        self.alpha, self.warmup, self.host_ms = float(alpha), int(warmup), float(host_ms)
        self.bw = self.comp = self.vbytes = None      # bytes per ms, ms, bytes
        self.codec, self.frozen, self.n_obs, self.low = "bf16", False, 0, 0
        self.log = []                                 # (step, codec, gamma_low, Mbit/s, compute ms)

    def _ewma(self, old, new):
        return new if old is None else (1 - self.alpha) * old + self.alpha * new

    def observe(self, up_bytes, cycle_ms, cloud_ms, edge_ms):
        link = max(float(cycle_ms) - float(cloud_ms), 0.0)
        transfer = max(link - self.rtt_ms - self.host_ms, 0.05)
        self.bw = self._ewma(self.bw, float(up_bytes) / transfer)
        self.vbytes = self._ewma(self.vbytes, float(up_bytes))
        self.comp = self._ewma(self.comp, float(edge_ms) + float(cloud_ms))
        self.n_obs += 1

    def ready(self):
        return self.n_obs >= self.warmup and self.bw is not None

    def choose(self, n_rows, d):
        if self.ready() and not self.frozen:
            t16 = self.comp + self.rtt_ms + payload_bytes("bf16", n_rows, d) / self.bw
            best, t_best = "bf16", t16
            for c in self.allowed:
                t = self.comp + self.rtt_ms + payload_bytes(c, n_rows, d) / self.bw
                if t < t_best:
                    best, t_best = c, t
            self.codec = best if (t16 - t_best) / t16 > self.lam else "bf16"
            if self.mode == "per_request":
                self.frozen = True
        if self.allow_lower_gamma and self.ready():
            net = self.rtt_ms + self.vbytes / self.bw
            self.low = int(net / (self.comp + net) > self.net_share)
        self.log.append((len(self.log) + 1, self.codec, self.low,
                         None if self.bw is None else self.bw * 8 / 1e3, self.comp))
        return self.codec

    def gamma_flag(self):
        return self.low

    def summary(self):
        return {"codec": self.codec, "throughput_mbps": None if self.bw is None else self.bw * 8 / 1e3,
                "compute_ms": self.comp, "gamma_low_steps": sum(1 for x in self.log if x[2])}
