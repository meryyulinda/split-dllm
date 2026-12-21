"""DASR edge client: the edge half of the model, the backend selector and the link-aware
codec choice. Talks to a DASR cloud server (dasr_framework/cloud.py).

Command line (run from the repository root, or from dasr_experiments/ with PYTHONPATH=..):
  python -m dasr_framework.edge --cloud 127.0.0.1:7000 --prompt "What is 17 * 23?"
  python -m dasr_framework.edge --cloud 127.0.0.1:7000 --prompts questions.jsonl --out answers.jsonl
      (one JSON object per line with "prompt" and optional Request fields)
Options: --temperature T (> 0 selects dLLM-Cache), --official-decoding, --codec
  {auto,bf16,int8,int4,int8_delta}, --allow-int4, --allow-lower-gamma, --slowdown s,
  --max-new-tokens n, --split k (must match the server), --backends.

Library:
  from dasr_framework.edge import DASREdge, Request
  edge = DASREdge("127.0.0.1:7000", split=4)
  out = edge.generate(Request("What is 17 * 23?"))      # dict: text, backend, latency_s, ...

Per request:
  backend selector  dLLM-Cache if the application samples (temperature > 0) or needs the
                    model's official decoding; Fast-dLLM otherwise (greedy, far fewer steps).
  codec             "auto" (default): bf16 for the first two steps, then INT8 (or INT4 if
                    allow_int4) when it shortens a step by more than 10%, for the rest of the
                    request (dasr_framework/controller.py); or a fixed codec.
  gamma             Fast-dLLM's threshold is lowered from 0.9 to 0.7 at steps at which the
                    link dominates, only if allow_lower_gamma (opt-in).
  refresh           dLLM-Cache: the adaptive refresh rule by default (the task of a request is
                    unknown); "official" uses dLLM-Cache's GSM8K schedule (Kp=25, Kr=2).
One edge client serves one user at a time (dLLM-Cache's edge cache is one object per
process); run one client per user.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]      # split-dllm/
ROOT = REPO / "dasr_experiments"                              # research code (src/, configs/), outputs/
for _p in (REPO, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402
import transformers  # noqa: E402

from dasr_framework.controller import EdgeCodecController  # noqa: E402
from src.remote_split import (ENCODINGS, F_BYE, F_PING, EdgeRunner, connect,  # noqa: E402
                              import_dllm_cache, load_edge_model, recv_frame, send_frame)

try:
    import configs.experiment_config as cfg
except Exception:  # pragma: no cover
    cfg = None


def setting(name, default):
    return getattr(cfg, name, default) if cfg is not None else default


MODEL_NAME = setting("MODEL_NAME", "Dream-org/Dream-v0-Instruct-7B")


def _path(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


@dataclass
class Request:
    prompt: str
    temperature: float = 0.0          # > 0: sampling -> dLLM-Cache backend
    official_decoding: bool = False   # the model's own sampler and steps -> dLLM-Cache
    max_new_tokens: int = 256
    codec: str = "auto"               # auto | bf16 | int8 | int4 | int8_delta
    allow_int4: bool = False
    allow_lower_gamma: bool = False   # Fast-dLLM: gamma 0.7 on slow links (opt-in)
    refresh: str = "adaptive"         # dLLM-Cache schedule: adaptive (default: the task is unknown)
                                      # | official (Kp=25, Kr=2, tuned for GSM8K)
    seed: int = 42
    case_id: str = ""
    extra: dict = field(default_factory=dict)


def select_backend(req, available):
    """The backend selector: dLLM-Cache when the application samples or needs the model's
    official decoding, Fast-dLLM otherwise."""
    want = "dllm_cache" if (req.temperature > 0 or req.official_decoding) else "fastdllm"
    if want not in available:
        raise ValueError(f"request needs the {want} backend, but the edge loaded {sorted(available)}")
    return want


class DASREdge:
    def __init__(self, cloud_addr, split=4, backends=("fastdllm", "dllm_cache"),
                 device="cuda:0", slowdown=1.0, rtt_pings=5):
        self.addr, self.split = cloud_addr, int(split)
        self.tok = transformers.AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.mask_id = int(self.tok.mask_token_id)
        dev = torch.device(device)
        models, api = {}, None
        if self.split > 0:
            if "dllm_cache" in backends:
                api = import_dllm_cache(_path(setting("EXP9A_OFFICIAL_CACHE_REPO", "../../dLLM-cache-official")))
                models["dllm_cache"] = load_edge_model("dllm_cache", MODEL_NAME, self.split, dev)
            if "fastdllm" in backends:
                models["fastdllm"] = load_edge_model("fastdllm", MODEL_NAME, self.split, dev,
                                                     _path(setting("FASTDLLM_REPO", "../../Fast-dLLM")))
        self.backends = set(backends)
        self.runner = EdgeRunner(models, dev, api=api, slowdown=slowdown)
        self.sock = None
        self.rtt_ms = None
        self.rtt_pings = int(rtt_pings)

    # ------------------------------------------------------------ connection
    def connect(self):
        if self.sock is None:
            self.sock = connect(self.addr)
            self.sock.settimeout(900)
            self.rtt_ms = self.ping(self.rtt_pings)
        return self.sock

    def ping(self, n=5):
        best = None
        for _ in range(n):
            t = time.perf_counter()
            send_frame(self.sock, F_PING, b"x")
            ftype, _, _ = recv_frame(self.sock)
            if ftype != F_PING:
                raise RuntimeError(f"expected PING, got frame type {ftype}")
            ms = (time.perf_counter() - t) * 1e3
            best = ms if best is None else min(best, ms)
        return best

    def close(self):
        if self.sock is not None:
            try:
                send_frame(self.sock, F_BYE)
            except OSError:
                pass
            self.sock.close()
            self.sock = None

    # ------------------------------------------------------------ one request
    def session_cfg(self, req, backend):
        enc = req.codec
        if enc not in ENCODINGS:
            raise ValueError(f"codec {enc!r}; choose from {sorted(ENCODINGS)}")
        if self.split == 0:
            enc = "bf16"                      # cloud-only: nothing crosses the split
        c = {"backend": backend, "split": self.split, "encoding": enc, "anchor_interval": 32,
             "new_tokens": int(req.max_new_tokens), "seed": int(req.seed), "case_id": req.case_id}
        if backend == "fastdllm":
            c.update(cache="dual", decode="threshold", block_length=32, gamma_high=0.9, gamma_low=0.7,
                     allow_lower_gamma=bool(req.allow_lower_gamma))
        else:
            t = req.temperature if req.temperature > 0 else 0.1   # Dream's official GSM8K sampler
            c.update(steps=int(req.max_new_tokens), temperature=float(t), top_p=0.9,
                     policy=req.refresh, prompt_tail_rows=1, transfer_ratio=0.25)
        return c

    def prompt_ids(self, prompt):
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           add_generation_prompt=True, tokenize=True)
        return list(map(int, ids))

    def generate(self, req):
        backend = select_backend(req, self.backends)
        sock = self.connect()
        c = self.session_cfg(req, backend)
        if backend == "dllm_cache" and c["policy"] == "official":
            c["policy"] = list(setting("EXP11_CACHE_POLICY", ("fixed", 25, 2, 0.25)))
        elif backend == "dllm_cache" and c["policy"] == "adaptive":
            c["policy"] = list(setting("EXP11_ADAPTIVE_POLICY", None))
        ctl = None
        if c["encoding"] == "auto":
            ctl = EdgeCodecController(self.rtt_ms, allow_int4=req.allow_int4,
                                      allow_lower_gamma=req.allow_lower_gamma and backend == "fastdllm")
        ids = self.prompt_ids(req.prompt)
        answer, info = self.runner.session(sock, c, ids, self.mask_id, controller=ctl)
        text = self.tok.decode(answer, skip_special_tokens=True)
        out = {"text": text, "backend": backend, "encoding": c["encoding"],
               "latency_s": info["edge_wall_s"], "steps": info["n_steps"],
               "up_mb": info["edge_up_bytes"] / 1e6, "edge_s": info["edge_compute_ms"] / 1e3,
               "cloud_s": info.get("cloud_gen_s"), "codec_steps": info.get("edge_codec_steps"),
               "gamma_low_steps": info.get("gamma_low_steps", 0), "rtt_ms": self.rtt_ms}
        if ctl is not None:
            out["controller"] = ctl.summary()
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="DASR edge client")
    ap.add_argument("--cloud", required=True, help="host:port of the DASR cloud server")
    ap.add_argument("--split", type=int, default=4)
    ap.add_argument("--backends", default="fastdllm,dllm_cache")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--slowdown", type=float, default=1.0, help="emulate an edge s times slower")
    ap.add_argument("--prompt")
    ap.add_argument("--prompts", help="JSON lines with 'prompt' and optional Request fields")
    ap.add_argument("--out", help="write one JSON line per answer")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--official-decoding", action="store_true")
    ap.add_argument("--codec", default="auto")
    ap.add_argument("--allow-int4", action="store_true")
    ap.add_argument("--allow-lower-gamma", action="store_true")
    ap.add_argument("--refresh", default="adaptive", choices=["adaptive", "official"],
                    help="dLLM-Cache refresh schedule (default: the adaptive rule)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    a = ap.parse_args(argv)
    if not (a.prompt or a.prompts):
        ap.error("give --prompt or --prompts")
    base = dict(temperature=a.temperature, official_decoding=a.official_decoding,
                max_new_tokens=a.max_new_tokens, codec=a.codec, allow_int4=a.allow_int4,
                allow_lower_gamma=a.allow_lower_gamma, refresh=a.refresh)
    reqs = [Request(a.prompt, **base)] if a.prompt else []
    if a.prompts:
        for line in Path(a.prompts).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                known = {k: d[k] for k in Request.__dataclass_fields__ if k in d}
                reqs.append(Request(**{**base, **known}))
    edge = DASREdge(a.cloud, a.split, [b.strip() for b in a.backends.split(",") if b.strip()],
                    a.device, a.slowdown)
    out = open(a.out, "a", encoding="utf-8") if a.out else None
    try:
        for i, r in enumerate(reqs):
            res = edge.generate(r)
            print(f"[{i + 1}/{len(reqs)}] {res['backend']} {res['latency_s']:.2f} s, {res['steps']} steps, "
                  f"{res['up_mb']:.1f} MB, codecs {res['codec_steps']}, gamma-low steps "
                  f"{res['gamma_low_steps']}\n{res['text']}\n", flush=True)
            if out:
                out.write(json.dumps({**asdict(r), **res}) + "\n")
                out.flush()
    finally:
        edge.close()
        if out:
            out.close()


if __name__ == "__main__":
    main()
