"""DASR cloud server: the cloud half of the model for any number of edge devices.

  python -m dasr_framework.cloud --split 4 --port 7000 [--backends fastdllm,dllm_cache] [--host 127.0.0.1]

Run from the repository root (split-dllm/), or from dasr_experiments/ with PYTHONPATH=.. ; the framework
uses the research code in dasr_experiments/src and dasr_experiments/configs. Loads Dream once per backend, keeps only layers k+1..L of each (or all
layers with --split 0, cloud-only), and listens for edge connections (protocol:
src/remote_split.py). Every connection is served in its own thread and CUDA stream on the
shared model, as in Exp22 (no batching):
  * Fast-dLLM backend (block-wise cache, parallel decoding): users run concurrently;
  * dLLM-Cache backend (feature cache, the model's own sampler): one answer at a time,
    because dLLM-Cache keeps its state in one global object per process.
Per answer, the edge's BEGIN says which backend and settings to use (the edge's backend
selector decides, dasr_framework/edge.py); with allow_lower_gamma, Fast-dLLM's sampler uses the
lower threshold at the steps at which the edge asks for it.
One line per answer is appended to dasr_experiments/outputs/dasr_cloud_logs/<backends>_k<split>.jsonl.
It listens on 127.0.0.1 by default; a remote edge reaches it through an SSH tunnel
(see dasr_experiments/experiments/EXP21_NOTES.md) or set --host.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]      # split-dllm/
ROOT = REPO / "dasr_experiments"                              # research code (src/, configs/), outputs/
for _p in (REPO, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from src.remote_split import (F_BEGIN, F_BYE, F_DONE, F_PING, RemoteLink, ThreadLinks,  # noqa: E402
                              _tune, import_dllm_cache, recv_frame, send_frame, strip_edge)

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


def load_backend(backend, device):
    """(model, tokenizer, dLLM-Cache api or None) on `device`, all layers."""
    if backend == "fastdllm":
        from src.fastdllm_split import load_fastdllm_model
        model, tok = load_fastdllm_model("dream", MODEL_NAME, _path(setting("FASTDLLM_REPO", "../../Fast-dLLM")),
                                         device=device)
        return model, tok, None
    from transformers import AutoModel, AutoTokenizer
    api = import_dllm_cache(_path(setting("EXP9A_OFFICIAL_CACHE_REPO", "../../dLLM-cache-official")))
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, trust_remote_code=True)
    return model.to(device).eval(), tok, api


def policy_of(c):
    p = c.get("policy", "official")
    if p == "official":
        return tuple(setting("EXP11_CACHE_POLICY", ("fixed", 25, 2, 0.25)))
    if p == "adaptive":
        return tuple(setting("EXP11_ADAPTIVE_POLICY", None))
    return tuple(p)


def run_session(c, model, tok, api, link, device, backend, conn):
    """One answer. Returns the DONE info (incl. the last commits)."""
    ids = torch.tensor([c["prompt_ids"]], dtype=torch.long, device=device)
    plen, n_tok = int(ids.shape[1]), int(c["new_tokens"])
    if link is not None:
        link.sock = conn
    t0 = time.perf_counter()
    if backend == "fastdllm":
        from src.fastdllm_split import kv_generate
        hi, lo = float(c.get("gamma_high", 0.9)), float(c.get("gamma_low", 0.7))
        threshold = ((lambda: lo if link.gamma_low else hi)
                     if (link is not None and c.get("allow_lower_gamma")) else hi)
        res = kv_generate(model, "dream", tok, ids, n_tok, int(c.get("block_length", 32)), int(c["seed"]),
                          cache="dual", decode="threshold", threshold=threshold,
                          temperature=0.0, top_p=None, link=link,
                          link_cfg={"encoding": c["encoding"], "anchor_interval": c.get("anchor_interval", 32),
                                    "cache": "dual"} if link is not None else None,
                          device=device)
    else:
        from src.feature_cache_ext import generate as dream_generate
        mask = torch.ones_like(ids)
        res = dream_generate(model, tok, ids, mask, n_tok, int(c.get("steps", n_tok)), int(c["seed"]),
                             alg="entropy", temperature=float(c["temperature"]),
                             top_p=c.get("top_p"), cache_api=api, policy=policy_of(c),
                             prompt_tail_rows=int(c.get("prompt_tail_rows", 1)),
                             capture_trajectory=False, log_confidence=False, link=link,
                             link_cfg={"rows": "cache_aware", "encoding": c["encoding"],
                                       "anchor_interval": c.get("anchor_interval", 32)}
                             if link is not None else None)
    gen_s = time.perf_counter() - t0
    gen = res["generated_ids"].to(device)
    with torch.inference_mode():
        full = torch.cat([ids, gen.unsqueeze(0)], 1)
        if link is not None and link.record is not None:
            idx = torch.nonzero(full[0] != link.record[0]).squeeze(1)
        else:                                   # cloud-only: the edge holds only the prompt
            idx = torch.arange(plen, full.shape[1], device=device)
        final_pos, final_tok = idx.tolist(), full[0, idx].tolist()
    steps = res.get("split_steps") or []
    gammas = res.get("gammas") or []
    return {"final_pos": final_pos, "final_tok": final_tok, "backend": backend,
            "cloud_gen_s": gen_s,
            "n_steps": len(steps) or int(res.get("n_steps") or c.get("steps", 0)),
            "cloud_ms": sum(s.get("cloud_ms", 0) for s in steps),
            "sample_ms": sum(s.get("sample_ms", 0) for s in steps),
            "wire_ms": sum(s.get("wire_ms", 0) for s in steps),
            "up_bytes": sum(s.get("up_bytes", 0) for s in steps),
            "gamma_low_steps": sum(1 for g in gammas if g < float(c.get("gamma_high", 0.9))),
            "codec_steps": {str(k): sum(1 for s in steps if s.get("codec") == k)
                            for k in sorted({s.get("codec") for s in steps if "codec" in s})}}


class Server:
    def __init__(self, backends, split, device):
        self.split, self.device = int(split), torch.device(device)
        self.backends = {}
        for b in backends:
            model, tok, api = load_backend(b, self.device)
            router = None
            if self.split > 0:
                router = ThreadLinks(model)
                strip_edge(model, self.split, router)
            self.backends[b] = {"model": model, "tok": tok, "api": api, "router": router}
        self.cache_lock = threading.Lock()      # dLLM-Cache: one answer at a time
        self.log_lock = threading.Lock()
        logdir = ROOT / "outputs" / "dasr_cloud_logs"
        logdir.mkdir(parents=True, exist_ok=True)
        self.logfile = logdir / f"{'+'.join(self.backends)}_k{self.split}.jsonl"

    def serve_connection(self, conn, peer):
        stream = torch.cuda.Stream(self.device)
        links = {}
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                while True:
                    ftype, body, _ = recv_frame(conn)
                    if ftype == F_BYE:
                        break
                    if ftype == F_PING:
                        send_frame(conn, F_PING, bytes(body))
                        continue
                    if ftype != F_BEGIN:
                        raise RuntimeError(f"cloud: unexpected frame type {ftype}")
                    c = json.loads(bytes(body).decode())
                    b = c["backend"]
                    if b not in self.backends:
                        raise RuntimeError(f"backend {b!r} not loaded (have {list(self.backends)})")
                    be = self.backends[b]
                    link = None
                    if self.split > 0:
                        if b not in links:
                            links[b] = RemoteLink(be["model"], self.device,
                                                  be["model"].config.hidden_size, hook=False)
                        link = links[b]
                        be["router"].set(link)
                    t0 = time.time()
                    lock = self.cache_lock if b == "dllm_cache" else _NoLock()
                    with lock:
                        info = run_session(c, be["model"], be["tok"], be["api"], link,
                                           self.device, b, conn)
                    send_frame(conn, F_DONE, json.dumps(info).encode())
                    rec = {"start": t0, "end": time.time(), "peer": f"{peer[0]}:{peer[1]}",
                           "case_id": c.get("case_id"), "encoding": c.get("encoding"),
                           **{k: v for k, v in info.items() if not k.startswith("final")}}
                    with self.log_lock, self.logfile.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
        except (EOFError, ConnectionError, OSError) as exc:
            print(f"{time.strftime('%F %T')} {peer}: connection ended: {exc!r}", flush=True)
        except Exception as exc:  # one user's error must not stop the others
            print(f"{time.strftime('%F %T')} {peer}: ERROR {exc!r}", flush=True)
            raise
        finally:
            conn.close()
            for link in links.values():
                link.active = False

    def listen(self, host, port):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(64)
        print(f"DASR cloud | backends {list(self.backends)} | split after layer {self.split} | "
              f"{torch.cuda.get_device_name(self.device)} | "
              f"{torch.cuda.memory_allocated(self.device) / 2**30:.1f} GiB | listening on {host}:{port}",
              flush=True)
        while True:
            conn, peer = srv.accept()
            _tune(conn)
            threading.Thread(target=self.serve_connection, args=(conn, peer), daemon=True,
                             name=f"user-{peer[1]}").start()


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="DASR cloud server")
    ap.add_argument("--split", type=int, default=4, help="edge runs layers 1..k (0 = cloud-only)")
    ap.add_argument("--port", type=int, default=7000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backends", default="fastdllm,dllm_cache")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    torch.cuda.set_device(torch.device(a.device))
    Server([b.strip() for b in a.backends.split(",") if b.strip()], a.split, a.device).listen(a.host, a.port)


if __name__ == "__main__":
    main()
