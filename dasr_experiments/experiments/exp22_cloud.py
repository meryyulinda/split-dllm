"""Exp22 cloud program: one cloud model serving several edge devices at the same time.

Like exp21_cloud.py (same protocol, src/remote_split.py), but every connection is served
in its own thread and CUDA stream, all on ONE copy of the model, so that answers for
different users run concurrently on the cloud GPU. No batching: each user's steps are
separate model calls that share the GPU.

--backend dllm_cache (December 2026): the official dLLM-Cache keeps its cache in ONE object
per process (dllm_cache/cache/Cache.py: a Singleton whose state lives in the instance's
__dict__; new_instance() re-initialises that same object). Every user therefore gets a state
dictionary of its own (CacheMux): it is set up under a lock when the user's answer starts, and
at every denoising step it is installed on the shared object from the first cloud layer until
the last one has run (the step counter and every cache read/write happen inside those layers),
under the same lock. Users thus take turns step by step on the GPU, while their network waits
and the steps of other users overlap. The official hooks are registered once for the whole
process instead of once per answer. The edge asks for greedy decoding (temperature 0) in
Exp22, so that every user's steps match its recording exactly.

Run from dasr_experiments/ (started by run_exp22.sh):
  CUDA_VISIBLE_DEVICES=1 python experiments/exp22_cloud.py --split 4 --port 6200 [--backend dllm_cache]
--split 0 = cloud-only (the cloud runs every layer; the edge only sends the prompt).

Every answer is appended to outputs/exp22_cloud_logs/<backend>_k<split>.jsonl with its
thread, start and end times and the cloud's per-answer statistics.
"""
import argparse
import json
import socket
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from exp10_common import ROOT  # noqa: E402
from exp21_cloud import load, run_session  # noqa: E402
from src.remote_split import (F_BEGIN, F_BYE, F_DONE, RemoteLink, ThreadLinks,  # noqa: E402
                              _tune, recv_frame, send_frame, strip_edge)


class CacheMux:
    """One dLLM-Cache state per user on the official, process-wide dLLMCache object."""

    def __init__(self, api, model, hook_module=None):
        from src.feature_cache_ext import HOOK_MODULE
        hook_module = hook_module or HOOK_MODULE
        self.dLLMCache, self.cfg_cls, register, _logout = api
        self.inst = self.dLLMCache()                # the Singleton's one object
        self.lock = threading.Lock()
        self.tl = threading.local()
        self.hook_module = hook_module
        self.tail_rows = None
        register(model, "model.layers")             # once, for every user
        layers = model.model.layers
        layers[0].register_forward_pre_hook(self._enter)
        layers[-1].register_forward_hook(self._exit)

    # one denoising step of the calling thread's user
    def _enter(self, module, args):
        state = getattr(self.tl, "state", None)
        if state is None:
            raise RuntimeError("dLLM-Cache step outside a user session")
        self.lock.acquire()
        self.tl.held = True
        self.inst.__dict__ = state

    def _exit(self, module, args, output):
        self.release()
        return None

    def release(self):
        if getattr(self.tl, "held", False):
            self.tl.held = False
            self.lock.release()

    @staticmethod
    def step_of(state):
        cnt = state["_dLLMCache__step_counter"][state["cache_type"]]
        return max(list(cnt.values()), default=1)

    def install_prompt_tail(self, rows):
        """Dream's prompt-tail fix (feature_cache_ext): patched once for all users."""
        import torch as _t
        if self.tail_rows is not None:
            if rows != self.tail_rows:
                raise RuntimeError(f"prompt_tail_rows {rows} differs from {self.tail_rows}")
            return
        self.tail_rows = rows
        if rows <= 0:
            return
        hook_mod = sys.modules[self.hook_module]

        def refresh_index(new_features, cached_features=None, transfer_ratio=0.5, layer_id=0):
            _, gen_len, _ = new_features.shape
            k = int(gen_len * transfer_ratio)
            cos = _t.nn.functional.cosine_similarity(new_features, cached_features, dim=-1)
            cos[:, :rows] = -2.0
            return _t.topk(cos, largest=False, k=k).indices
        hook_mod.refresh_index = refresh_index

    @contextmanager
    def session(self, model, api, prompt_len, policy, prompt_tail_rows=0, force_prompt_tail=True,
                blocks_path="model.layers", hook_module=None):
        """Replaces src.feature_cache_ext.feature_cache_session in this process."""
        from src.feature_cache_ext import RefreshController, make_policy
        policy = make_policy(policy)
        tail = int(prompt_tail_rows)
        split = int(prompt_len) - tail
        if tail and force_prompt_tail:
            self.install_prompt_tail(tail)
        controller = RefreshController(policy)
        kp = policy.prompt_interval if policy.kind == "fixed" else 1
        kr = policy.gen_interval if policy.kind == "fixed" else 1
        inst = self.inst
        with self.lock:
            inst.__dict__ = {}                       # this user's own state from here on
            self.dLLMCache.new_instance(**asdict(self.cfg_cls(
                prompt_interval_steps=int(kp), gen_interval_steps=int(kr),
                transfer_ratio=float(policy.transfer_ratio))))
            inst.refresh_gen = lambda layer_id=0: controller.decide(inst.current_step)[0]
            inst.refresh_prompt = lambda layer_id=0: controller.decide(inst.current_step)[1]
            inst.reset_cache(split)
            state = inst.__dict__
        controller.step_fn = lambda: self.step_of(state)
        self.tl.state = state
        try:
            yield controller
        finally:
            self.release()
            self.tl.state = None


def install_mux(api, model):
    """Route every dLLM-Cache session of this process through one CacheMux."""
    import src.feature_cache_ext as fce
    from src.remote_split import RemoteLink
    mux = CacheMux(api, model)
    fce.feature_cache_session = mux.session

    def cache_step(link):          # RemoteLink asks before the layers run: the user's own state
        state = getattr(mux.tl, "state", None)
        if state is None:
            raise RuntimeError("RemoteLink step outside a user session")
        cnt = state["_dLLMCache__step_counter"][state["cache_type"]]
        return (max(cnt.values()) if cnt else 0) + 1
    RemoteLink._cache_step = cache_step
    return mux


def serve(conn, peer, model, tok, router, device, split, logfile, lock, backend="fastdllm",
          api=None):
    stream = torch.cuda.Stream(device)
    link = RemoteLink(model, device, model.config.hidden_size, hook=False) if split > 0 else None
    if router is not None:
        router.set(link)
    try:
        with torch.cuda.device(device), torch.cuda.stream(stream):
            while True:
                ftype, body, _ = recv_frame(conn)
                if ftype == F_BYE:
                    break
                if ftype != F_BEGIN:
                    raise RuntimeError(f"cloud: unexpected frame type {ftype}")
                c = json.loads(bytes(body).decode())
                t0 = time.time()
                if c.get("backend", "fastdllm") != backend:
                    raise RuntimeError(f"this cloud serves {backend}, not {c.get('backend')}")
                info, _steps = run_session(c, model, tok, api, link, device, backend, conn)
                send_frame(conn, F_DONE, json.dumps(info).encode())
                rec = {"start": t0, "end": time.time(), "thread": threading.current_thread().name,
                       "peer": f"{peer[0]}:{peer[1]}", "case_id": c.get("case_id"),
                       "user": c.get("user"), "users": c.get("users"), "link": c.get("link"),
                       "encoding": c.get("encoding"),
                       **{k: v for k, v in info.items() if not k.startswith("final")}}
                with lock:
                    with logfile.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
    except (EOFError, ConnectionError, OSError) as exc:
        print(f"{time.strftime('%F %T')} {peer}: connection ended: {exc!r}", flush=True)
    except Exception as exc:   # one user's error must not stop the others
        print(f"{time.strftime('%F %T')} {peer}: ERROR {exc!r}", flush=True)
        raise
    finally:
        conn.close()
        if link is not None:
            link.active = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=4)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backend", choices=["fastdllm", "dllm_cache"], default="fastdllm")
    a = ap.parse_args()
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    name = f"{a.backend}_k{a.split}"
    model, tok, api = load(a.backend, device)
    router = None
    if a.split > 0:
        router = ThreadLinks(model)
        strip_edge(model, a.split, router)
    if a.backend == "dllm_cache":
        install_mux(api, model)      # after strip_edge: hooks on the cloud's own layers
    logdir = ROOT / "outputs" / "exp22_cloud_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logfile, lock = logdir / f"{name}.jsonl", threading.Lock()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(64)
    print(f"Exp22 cloud | {name} | {torch.cuda.get_device_name(device)} | "
          f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GiB of weights | "
          f"listening on {a.host}:{a.port}", flush=True)
    while True:
        conn, peer = srv.accept()
        _tune(conn)
        threading.Thread(target=serve, name=f"user-{peer[1]}", daemon=True,
                         args=(conn, peer, model, tok, router, device, a.split, logfile,
                               lock, a.backend, api)).start()


if __name__ == "__main__":
    main()
