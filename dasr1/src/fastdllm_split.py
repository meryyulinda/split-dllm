"""Fast-dLLM (block-wise KV cache + parallel decoding) on the DASR two-GPU split (Exp13).

Fast-dLLM (NVlabs, v1) changes two things that matter for a split:

  * DualCache: at the start of every block of `block_length` answer tokens the
    model runs once over the whole sequence and keeps the keys/values of every
    layer; inside the block it only runs the block's rows, attending to the
    cached prefix and suffix. With the row rule of the paper, S_t = R_t u L_t,
    the boundary of an in-block step is exactly the block's rows: the edge sends
    `block_length` rows instead of n.
  * Parallel decoding: inside a block, every masked position whose confidence is
    >= threshold gamma is committed at once (at least one per step), so a block
    needs far fewer denoising steps -> fewer network round trips.

Both halves keep the KV cache of their own layers on their own GPU; only the
boundary rows of the rows being computed cross the link.

Exp14 adds block-start row reuse to the link (reuse=True): at a block-start step
the edge still computes every row (it needs them for its own cache) but sends only
the rows whose token changed since the cloud last received that row, plus the
rows that predict the current block; the cloud reuses its stored copy of every
other row (approximate, like DualCache itself). refresh_every=m sends all rows at
every m-th block start.

Exp16 (real link): with `link.wire = src.net_wire.Wire(...)` the boundary rows and
the committed tokens travel as bytes through a relay process (src/net_wire.py); the
cloud layers read only the rows decoded from the received bytes. Row reuse is not
supported on the real link.

This module provides
  load_fastdllm_model(arch, name, repo)   Fast-dLLM's modified Dream / LLaDA model, or
                                          iLLaDA with our DualCache forward (arch "illada",
                                          src/illada_support.py; same calls as LLaDA)
  KVBlockLink                              split link for variable-length forwards
  kv_generate(...)                         DualCache / no-cache x fixed / threshold
                                           decoding, Dream logit shift handled as in
                                           Fast-dLLM (first block token committed at
                                           the block-start full forward)
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.split_runtime import (ABS_CODECS, DOWN_HEADER_B, DOWN_PER_TOKEN_B, UP_HEADER_B, _move,
                               model_parts, quantize_abs)
from src.utils import set_seed

DREAM_MODEL_NAME = "Dream-org/Dream-v0-Instruct-7B"
LLADA_MODEL_NAME = "GSAI-ML/LLaDA-8B-Instruct"
LLADA_MASK_ID = 126336


# --------------------------------------------------------------------------- loading
def import_fastdllm(arch, repo):
    """Import Fast-dLLM's v1/<arch>/model package under a unique name."""
    root = Path(repo).expanduser().resolve() / "v1" / arch / "model"
    if not (root / "__init__.py").is_file():
        raise FileNotFoundError(
            f"Fast-dLLM checkout not found at {root}. Clone it with\n"
            f"  git clone https://github.com/NVlabs/Fast-dLLM.git <path>\n"
            f"and set FASTDLLM_REPO in configs/experiment_config.py to <path>.")
    name = f"fastdllm_{arch}_model"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root / "__init__.py",
                                                      submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_fastdllm_model(arch, model_name, repo, device="cuda"):
    from transformers import AutoTokenizer
    if arch == "illada":  # Fast-dLLM has no iLLaDA model: its DualCache forward, ported
        from src.illada_support import load_illada_fastdllm
        return load_illada_fastdllm(model_name, device)
    pkg = import_fastdllm(arch, repo)
    if arch == "dream":
        model = pkg.DreamModel.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                                               trust_remote_code=True)
    elif arch == "llada":
        # Fast-dLLM's own LLaDAConfig: its ModelConfig has fields the Hub config lacks
        # (e.g. train_max_sequence_length), filled with Fast-dLLM's defaults here.
        config = pkg.LLaDAConfig.from_pretrained(model_name)
        model = pkg.LLaDAModelLM.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                                                 config=config)
    else:
        raise ValueError(f"arch must be 'dream', 'llada' or 'illada', not {arch!r}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return model.to(device).eval(), tokenizer


def mask_token_id(arch, tokenizer):
    if arch == "llada":
        return LLADA_MASK_ID
    if arch == "illada":
        from src.illada_support import ILLADA_MASK_ID
        return ILLADA_MASK_ID
    if tokenizer.mask_token_id is None:
        raise RuntimeError("Dream tokenizer has no mask_token_id")
    return int(tokenizer.mask_token_id)


# --------------------------------------------------------------------------- link
class KVBlockLink:
    """Edge-cloud link for forwards over a variable chunk of rows.

    The generator calls set_chunk(offset, kind, block) before every model call; the
    boundary hook then transmits all rows of that chunk (exactly the rows the cloud
    computes and reads). Encodings:
      bf16        native rows                                         (exact)
      int8_delta  per-row INT8 delta vs the reference both sides hold at the same
                  absolute positions, fp16 scale, closed loop; bf16 anchor at the
                  first step and at least every `anchor_interval` steps (approximate)
    Row reuse (Exp14, reuse=True, block-start steps only): send the rows whose
    token changed since the cloud last received them, rows the cloud never
    received, and the span that predicts the current block (set_chunk(span=...));
    every other row is taken from the reference the cloud already holds. The
    payload then carries a 1-bit-per-row bitmap of the sent rows.
    reuse_scope="prompt" reuses prompt rows only and sends every answer row.
    Per-step statistics use the same columns as src.split_runtime.SplitLink, so
    experiments/exp11b_network_emulation.py works unchanged.
    """

    def __init__(self, model, split_layer, edge, cloud):
        self.k, self.edge, self.cloud = int(split_layer), edge, cloud
        parts = model_parts(model)
        self.handles = [
            parts.embed.register_forward_pre_hook(self._on_step_start),
            parts.layers[self.k].register_forward_pre_hook(self._on_boundary, with_kwargs=True),
            parts.head.register_forward_hook(self._on_cloud_end),
        ]
        for layer in parts.layers[self.k + 1:]:
            self.handles.append(layer.register_forward_pre_hook(self._on_cloud_layer,
                                                                with_kwargs=True))
        self.active = False
        self.wire = None          # Exp16: src.net_wire.Wire for a real link
        self.codec_ctl = None     # Exp18: src.net_controller.CodecController (encoding="adaptive")

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def begin(self, *, n_total, encoding="bf16", anchor_interval=32, reuse=False,
              refresh_every=0, reuse_scope="all", n_prompt=None):
        if encoding not in {"bf16", "int8_delta", "adaptive"} | ABS_CODECS:
            raise ValueError(f"encoding={encoding!r}")
        if encoding in ABS_CODECS and (reuse or self.wire is not None):
            raise ValueError(f"{encoding} (Exp19 baseline) supports neither row reuse nor the real link")
        if encoding == "adaptive":  # Exp18: bf16 or INT8 delta per step, chosen by codec_ctl
            if self.codec_ctl is None:
                raise ValueError("encoding='adaptive' needs link.codec_ctl")
            if reuse:
                raise ValueError("encoding='adaptive' does not support row reuse")
            self.codec_ctl.reset()
        self.n_total, self.encoding = int(n_total), encoding
        self.anchor_interval = int(anchor_interval)
        self.reuse, self.refresh_every = bool(reuse), int(refresh_every or 0)
        if reuse_scope not in {"all", "prompt"}:
            raise ValueError(f"reuse_scope={reuse_scope!r}")
        self.reuse_scope = reuse_scope   # "prompt": reuse prompt rows only, send every answer row
        self.n_prompt = None if n_prompt is None else int(n_prompt)
        if self.wire is not None:
            if self.reuse:
                raise ValueError("row reuse is not supported on the real link (Exp16)")
            self.wire.reset()
        self.cloud_ref = None    # Exp16: the cloud's copy of the INT8 reference
        self.ref = None          # (1, n_total, d) on the edge; the cloud holds the same values
        self.valid = None        # (n_total,) rows the cloud holds (reuse only)
        self.sent_tok = None     # (n_total,) token of each row when the cloud last got it
        self.last_anchor = 0
        self.step = 0
        self.offset, self.kind, self.block, self.span = 0, "full", 0, None
        self.ids = None
        self.memo, self.ev, self.stats = {}, [], []
        self.active = True

    def set_chunk(self, offset, kind, block, span=None):
        """span = (lo, hi) absolute rows that predict the current block (row reuse)."""
        self.offset, self.kind, self.block = int(offset), kind, int(block)
        self.span = None if span is None else (int(span[0]), int(span[1]))

    def end_step(self, n_commits):
        if self.active and self.stats:
            self.stats[-1]["n_commits"] = int(n_commits)

    def end(self):
        if not self.active:
            return []
        tail = torch.cuda.Event(enable_timing=True)
        tail.record(torch.cuda.current_stream(self.cloud))
        torch.cuda.synchronize(self.edge)
        torch.cuda.synchronize(self.cloud)
        rows = []
        for t, (ev, st) in enumerate(zip(self.ev, self.stats)):
            nxt = self.ev[t + 1]["sample_end"] if t + 1 < len(self.ev) else tail
            row = dict(st)
            row["edge_ms"] = ev["edge_start"].elapsed_time(ev["edge_end"])
            row["encode_ms"] = ev["edge_end"].elapsed_time(ev["encode_end"])
            row["cloud_ms"] = ev["cloud_start"].elapsed_time(ev["cloud_end"])
            row["sample_ms"] = ev["cloud_end"].elapsed_time(nxt)
            # committed tokens of this step go back to the edge (positions + ids)
            row["down_bytes"] = DOWN_HEADER_B + DOWN_PER_TOKEN_B * int(row.get("n_commits", 0))
            rows.append(row)
        self.active = False
        return rows

    # ------------------------------------------------------------------ hooks
    def _event(self, device):
        e = torch.cuda.Event(enable_timing=True)
        e.record(torch.cuda.current_stream(device))
        return e

    def _on_step_start(self, module, args):
        if not self.active:
            return None
        ev = {"sample_end": self._event(self.cloud)}
        self.step += 1
        self.memo = {}
        self.stats.append({"step": self.step, "kind": self.kind, "block": self.block,
                           "offset": self.offset, "n_commits": 0})
        if self.wire is not None:  # Exp16: committed tokens over the real link
            ids_edge, info = self.wire.downlink(args[0], self.offset, self.step)
            self.stats[-1].update(info)
            if self.codec_ctl is not None:
                self.codec_ctl.observe_down(info)
        else:
            ids_edge = args[0].to(self.edge)
        self.ids = ids_edge
        ev["edge_start"] = self._event(self.edge)
        self.ev.append(ev)
        return (ids_edge,) + tuple(args[1:])

    def _on_boundary(self, module, args, kwargs):
        if not self.active:
            return None
        ev = self.ev[-1]
        ev["edge_end"] = self._event(self.edge)
        h = args[0]
        m, d = h.shape[1], h.shape[2]
        lo, hi = self.offset, self.offset + m
        row_b = d * h.element_size()
        keep_ref = self.encoding not in {"bf16"} | ABS_CODECS or self.reuse
        if keep_ref and self.ref is None:
            self.ref = torch.zeros(1, self.n_total, d, dtype=h.dtype, device=h.device)
            self.valid = torch.zeros(self.n_total, dtype=torch.bool, device=h.device)
            self.sent_tok = torch.full((self.n_total,), -1, dtype=torch.long, device=h.device)
        refresh = self.refresh_every > 0 and self.block % self.refresh_every == 0
        sel = None               # None = every row of the chunk
        if self.reuse and self.kind == "full" and not refresh:
            ids = self.ids[0].to(h.device)
            sel = (ids != self.sent_tok[lo:hi]) | ~self.valid[lo:hi]
            if self.span is not None:
                a, b = max(self.span[0], lo) - lo, min(self.span[1], hi) - lo
                if b > a:
                    sel[a:b] = True
            if self.reuse_scope == "prompt" and self.n_prompt is not None:
                a = max(self.n_prompt, lo) - lo
                if a < m:
                    sel[a:] = True
        rows = h if sel is None else h[:, sel]
        r = int(rows.shape[1])
        codec = self.encoding
        if codec == "adaptive":  # Exp18: the controller picks this step's codec
            codec = "bf16" if self.step == 1 else self.codec_ctl.choose(self.step, r, d)
        anchor = codec not in ABS_CODECS and (
            self.step == 1 or codec == "bf16"
            or self.step - self.last_anchor >= self.anchor_interval)
        if codec in ABS_CODECS:  # Exp19 baselines: quantize the rows themselves
            enc, payload = quantize_abs(rows, codec)
        elif anchor:
            enc = rows
            payload = r * row_b
            if self.encoding != "bf16":
                self.last_anchor = self.step
        else:  # int8_delta against the synchronized reference at the same positions
            ref = self.ref[:, lo:hi] if sel is None else self.ref[:, lo:hi][:, sel]
            ref = ref.float()
            delta = rows.float() - ref
            scale = delta.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
            q = torch.clamp(torch.round(delta / scale), -127, 127)
            enc = (ref + q * scale.half().float()).to(h.dtype)
            payload = r * (d + 2)
            wire_q, wire_scale = q, scale.half().float()
        if sel is not None:
            payload += (m + 7) // 8          # bitmap of the rows that were sent
        if keep_ref:
            if sel is None:
                self.ref[:, lo:hi] = enc
                self.valid[lo:hi] = True
                if self.ids is not None and self.ids.shape[1] == m:
                    self.sent_tok[lo:hi] = self.ids[0].to(h.device)
            else:
                idx = torch.nonzero(sel).squeeze(1) + lo
                self.ref[:, idx] = enc
                self.valid[idx] = True
                self.sent_tok[idx] = self.ids[0].to(h.device)[idx - lo]
            new = self.ref[:, lo:hi]
        else:
            new = enc
        ev["encode_end"] = self._event(self.edge)
        self.stats[-1].update({
            "rows_sent": r, "rows_reused": int(m - r), "anchor": bool(anchor),
            "codec": "bf16" if anchor else codec,
            "up_bytes": UP_HEADER_B + int(payload),
            "full_bytes": self.n_total * row_b,   # static split without cache, for reference
        })
        if self.wire is not None:  # Exp16: real bytes; the cloud decodes what it received
            if self.cloud_ref is None and self.encoding != "bf16":
                self.cloud_ref = torch.zeros(1, self.n_total, d, dtype=h.dtype, device=self.cloud)
            if anchor:
                hidden, info = self.wire.uplink(self.step, lo, ev, raw=rows)
            else:
                hidden, info = self.wire.uplink(self.step, lo, ev, q=wire_q, scale=wire_scale,
                                                base=self.cloud_ref[:, lo:hi])
            if self.cloud_ref is not None:
                self.cloud_ref[:, lo:hi] = hidden
            self.stats[-1].update(info)
            if self.codec_ctl is not None:
                self.codec_ctl.observe_up(info, d)
        else:
            hidden = new.to(self.cloud)
        kwargs = _move(kwargs, self.cloud, self.memo)
        rest = _move(tuple(args[1:]), self.cloud, self.memo)
        ev["cloud_start"] = self._event(self.cloud)
        return (hidden,) + rest, kwargs

    def _on_cloud_layer(self, module, args, kwargs):
        if not self.active:
            return None
        return _move(tuple(args), self.cloud, self.memo), _move(kwargs, self.cloud, self.memo)

    def _on_cloud_end(self, module, args, output):
        if self.active:
            self.ev[-1]["cloud_end"] = self._event(self.cloud)
        return None


# --------------------------------------------------------------------------- sampling
def _top_p_logits(logits, top_p):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumulative > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_indices, remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


def propose(arch, logits, temperature, top_p):
    """(confidence, token) per position, as Fast-dLLM's samplers compute them."""
    if arch in {"llada", "illada"}:  # Gumbel-max in float64, confidence = softmax prob of the choice
        if temperature > 0:
            lg = logits.to(torch.float64)
            noise = torch.rand_like(lg)
            x0 = torch.argmax(lg.exp() / (-torch.log(noise)) ** temperature, dim=-1)
        else:
            x0 = torch.argmax(logits, dim=-1)
        p = F.softmax(logits.to(torch.float64), dim=-1)
        return torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1), x0
    lg = logits.float()  # Dream: temperature / top-p sampling, confidence = prob
    if temperature > 0:
        lg = lg / temperature
    if top_p is not None and top_p < 1:
        lg = _top_p_logits(lg, top_p)
    probs = torch.softmax(lg, dim=-1)
    if temperature > 0:
        x0 = torch.distributions.Categorical(probs=probs).sample()
        conf = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    else:
        conf, x0 = probs.max(dim=-1)
    return conf, x0


def select(conf, mask, quota=None, threshold=None):
    """Positions to commit: top-`quota` (fixed) or all >= threshold plus the best one."""
    neg = torch.finfo(conf.dtype).min
    conf = torch.where(mask, conf, torch.full_like(conf, neg))
    n_masked = int(mask.sum())
    if n_masked == 0:
        return torch.zeros_like(mask)
    if threshold is not None:
        pick = mask & (conf >= threshold)
        pick[0, int(torch.argmax(conf[0]))] = True
        return pick & mask
    k = max(1, min(int(quota), n_masked))
    pick = torch.zeros_like(mask)
    pick[0, torch.topk(conf[0], k).indices] = True
    return pick & mask


def tokens_per_step(n_masked, steps):
    """Uniform schedule: how many tokens each of `steps` steps commits."""
    base, rem = divmod(int(n_masked), int(steps))
    return [base + (1 if i < rem else 0) for i in range(steps)]


# --------------------------------------------------------------------------- generation
@torch.no_grad()
def kv_generate(model, arch, tokenizer, ids, gen_length, block_length, seed, *,
                cache="dual", decode="threshold", threshold=0.9, steps_per_block=None,
                temperature=0.0, top_p=None, link=None, link_cfg=None, device=None, var=False):
    """One generation with Fast-dLLM's block decoding.

    cache   "dual" (Fast-dLLM DualCache) or "none" (full forward every step)
    decode  "threshold" (parallel decoding, gamma = threshold) or "fixed"
            (steps_per_block steps per block; default block_length = 1 token/step)
    threshold  a number, or a function () -> gamma evaluated at every step (Exp18:
            the link's controller lowers gamma when the link is slow)
    Dream's logit shift: as in Fast-dLLM, the first token of a block is committed
    from the block-start full forward; inside the block the logits are shifted
    within the chunk, so position s+j is read from row s+j-1.
    Returns generated ids, number of steps (= model forwards = round trips),
    commits per step, wall time and the link's per-step statistics.
    var=True (iLLaDA only): iLLaDA's official variable-length decoding, see kv_generate_var.
    """
    if var:
        return kv_generate_var(model, arch, tokenizer, ids, gen_length, block_length, seed,
                               cache=cache, decode=decode, threshold=threshold,
                               steps_per_block=steps_per_block, temperature=temperature,
                               top_p=top_p, link=link, link_cfg=link_cfg, device=device)
    if cache not in {"dual", "none"} or decode not in {"threshold", "fixed"}:
        raise ValueError(f"cache={cache!r}, decode={decode!r}")
    if gen_length % block_length:
        raise ValueError("gen_length must be a multiple of block_length")
    steps_per_block = int(steps_per_block or block_length)
    device = torch.device(device) if device is not None else ids.device
    edge = link.edge if link is not None else device
    mask_id = mask_token_id(arch, tokenizer)
    lp = int(ids.shape[1])
    n = lp + int(gen_length)
    x = torch.full((1, n), mask_id, dtype=torch.long, device=device)
    x[:, :lp] = ids.to(device)
    commits = []

    shift = 1 if arch == "dream" else 0   # Dream predicts position i from row i-1
    gammas = []

    def _gamma():
        g = float(threshold()) if callable(threshold) else threshold
        gammas.append(g)
        return g

    def forward(lo, hi, kind, block, pkv=None, rp=None, use_cache=False, span=None):
        if link is not None:
            link.set_chunk(lo, kind, block, span=span)
        inp = x[:, lo:hi]
        if arch == "dream":
            if pkv is None:
                out = model(inp, "full", None, use_cache=use_cache)
            else:
                out = model(inp, "full", None, past_key_values=pkv, use_cache=True,
                            dual_cache=True, replace_position=rp)
        else:
            if pkv is None:
                out = model(inp, use_cache=use_cache)
            else:
                out = model(inp, past_key_values=pkv, use_cache=True, replace_position=rp)
        logits = out.logits
        if arch == "dream":  # Dream predicts position i from row i-1 (within this chunk)
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits, (out.past_key_values if use_cache else None)

    def apply(s, e, x0, pick):
        x[:, s:e] = torch.where(pick, x0.to(x.dtype), x[:, s:e])
        n_new = int(pick.sum())
        commits.append(n_new)
        if link is not None:
            link.end_step(n_new)

    set_seed(int(seed))
    if link is not None:
        link.begin(n_total=n, n_prompt=lp, **(link_cfg or {}))
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        for b in range(int(gen_length) // int(block_length)):
            s, e = lp + b * block_length, lp + (b + 1) * block_length
            quota = tokens_per_step(int((x[:, s:e] == mask_id).sum()), steps_per_block)
            i = 0
            if cache == "dual":
                logits, pkv = forward(0, n, "full", b, use_cache=True, span=(s - shift, e))
                conf, x0 = propose(arch, logits[:, s:e], temperature, top_p)
                mask_b = x[:, s:e] == mask_id
                if arch == "dream":  # first block token from the correctly shifted full logits
                    pick = torch.zeros_like(mask_b)
                    pick[0, 0] = bool(mask_b[0, 0])
                    if not pick.any():
                        pick = select(conf, mask_b, quota=1)
                else:
                    pick = select(conf, mask_b, quota=quota[0] if decode == "fixed" else None,
                                  threshold=_gamma() if decode == "threshold" else None)
                apply(s, e, x0, pick)
                i = 1
                rp = torch.zeros((1, n), dtype=torch.bool, device=edge)
                rp[:, s:e] = True
                while bool((x[:, s:e] == mask_id).any()):
                    logits, _ = forward(s, e, "block", b, pkv=pkv, rp=rp)
                    conf, x0 = propose(arch, logits, temperature, top_p)
                    mask_b = x[:, s:e] == mask_id
                    q = quota[i] if i < len(quota) else 1
                    pick = select(conf, mask_b, quota=q if decode == "fixed" else None,
                                  threshold=_gamma() if decode == "threshold" else None)
                    apply(s, e, x0, pick)
                    i += 1
            else:
                while bool((x[:, s:e] == mask_id).any()):
                    logits, _ = forward(0, n, "full", b, span=(s - shift, e))
                    conf, x0 = propose(arch, logits[:, s:e], temperature, top_p)
                    mask_b = x[:, s:e] == mask_id
                    q = quota[i] if i < len(quota) else 1
                    pick = select(conf, mask_b, quota=q if decode == "fixed" else None,
                                  threshold=_gamma() if decode == "threshold" else None)
                    apply(s, e, x0, pick)
                    i += 1
    except BaseException:
        if link is not None:
            link.active = False
        raise
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    split_steps = link.end() if link is not None else None
    return {"ms": elapsed_ms, "generated_ids": x[0, lp:].detach().cpu().long().clone(),
            "n_steps": len(commits), "commits": commits, "split_steps": split_steps,
            "gammas": gammas}


def kv_generate_var(model, arch, tokenizer, ids, gen_length, block_length, seed, *,
                    cache="dual", decode="threshold", threshold=0.9, steps_per_block=None,
                    temperature=0.0, top_p=None, link=None, link_cfg=None, device=None):
    """Fast-dLLM block decoding on iLLaDA's official variable-length schedule.

    As iLLaDA's var_generate (src/illada_support.py): each block of `block_length` masks is
    appended to the text so far (no masks for later blocks), decoded, and generation stops
    after the block that contains the end-of-sequence token; `gen_length` is the maximum
    (official: 2048), and the end-of-thinking boost is applied to every step's logits.
    cache="dual": a full forward over the current sequence at the block start (it caches
    every row's keys/values), then forwards over the block only, reading the cache
    (DualCache; with no later blocks it caches everything before the block). cache="none":
    a full forward every step. decode="fixed" with the default steps_per_block = one token
    per step, the official iLLaDA schedule. The link starts afresh at every block (the
    sequence grows); its per-step rows carry the block and the current sequence length.
    """
    if arch != "illada":
        raise ValueError("variable-length decoding is iLLaDA's (arch='illada')")
    from src.illada_support import (ILLADA_EOS_ID, end_think_boost, end_think_ids)
    if cache not in {"dual", "none"} or decode not in {"threshold", "fixed"}:
        raise ValueError(f"cache={cache!r}, decode={decode!r}")
    if gen_length % block_length:
        raise ValueError("gen_length must be a multiple of block_length")
    steps_per_block = int(steps_per_block or block_length)
    device = torch.device(device) if device is not None else ids.device
    edge = link.edge if link is not None else device
    mask_id = mask_token_id(arch, tokenizer)
    seq_ids = end_think_ids(tokenizer)
    lp = int(ids.shape[1])
    x = ids.to(device).clone()
    commits, gammas, split_steps = [], [], []

    def _gamma():
        g = float(threshold()) if callable(threshold) else threshold
        gammas.append(g)
        return g

    def forward(lo, hi, kind, block, s, e, pkv=None, rp=None, use_cache=False, span=None):
        if link is not None:
            link.set_chunk(lo, kind, block, span=span)
        if pkv is None:
            out = model(x[:, lo:hi], use_cache=use_cache)
        else:
            out = model(x[:, lo:hi], past_key_values=pkv, use_cache=True, replace_position=rp)
        cand = x == mask_id
        cand[:, :s] = False
        cand[:, e:] = False
        logits = end_think_boost(out.logits, x, lo, cand, lp, gen_length, seq_ids)
        return logits, (out.past_key_values if use_cache else None)

    def apply(s, e, x0, pick):
        x[:, s:e] = torch.where(pick, x0.to(x.dtype), x[:, s:e])
        n_new = int(pick.sum())
        commits.append(n_new)
        if link is not None:
            link.end_step(n_new)

    set_seed(int(seed))
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        for b in range(int(gen_length) // int(block_length)):
            s = int(x.shape[1])
            e, n = s + block_length, s + block_length
            x = torch.cat([x, torch.full((1, block_length), mask_id, dtype=torch.long,
                                         device=device)], dim=1)
            if link is not None:
                link.begin(n_total=n, n_prompt=lp, **(link_cfg or {}))
            step0 = len(commits)
            quota = tokens_per_step(block_length, steps_per_block)
            i = 0
            if cache == "dual":
                logits, pkv = forward(0, n, "full", b, s, e, use_cache=True, span=(s, e))
                conf, x0 = propose(arch, logits[:, s:e], temperature, top_p)
                mask_b = x[:, s:e] == mask_id
                pick = select(conf, mask_b, quota=quota[0] if decode == "fixed" else None,
                              threshold=_gamma() if decode == "threshold" else None)
                apply(s, e, x0, pick)
                i = 1
                rp = torch.zeros((1, n), dtype=torch.bool, device=edge)
                rp[:, s:e] = True
                while bool((x[:, s:e] == mask_id).any()):
                    logits, _ = forward(s, e, "block", b, s, e, pkv=pkv, rp=rp)
                    conf, x0 = propose(arch, logits, temperature, top_p)
                    mask_b = x[:, s:e] == mask_id
                    q = quota[i] if i < len(quota) else 1
                    pick = select(conf, mask_b, quota=q if decode == "fixed" else None,
                                  threshold=_gamma() if decode == "threshold" else None)
                    apply(s, e, x0, pick)
                    i += 1
            else:
                while bool((x[:, s:e] == mask_id).any()):
                    logits, _ = forward(0, n, "full", b, s, e, span=(s, e))
                    conf, x0 = propose(arch, logits[:, s:e], temperature, top_p)
                    mask_b = x[:, s:e] == mask_id
                    q = quota[i] if i < len(quota) else 1
                    pick = select(conf, mask_b, quota=q if decode == "fixed" else None,
                                  threshold=_gamma() if decode == "threshold" else None)
                    apply(s, e, x0, pick)
                    i += 1
            if link is not None:
                for st in link.end():
                    split_steps.append(dict(st, step=st.get("step", 0) + step0, block=b,
                                            seq_rows=n))
            if bool((x[:, s:e] == ILLADA_EOS_ID).any()):
                break
    except BaseException:
        if link is not None:
            link.active = False
        raise
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    generated = x[0, lp:].detach().cpu().long().clone()
    eos = (generated == ILLADA_EOS_ID).nonzero()
    if eos.numel():
        generated = generated[:int(eos[0]) + 1]
    return {"ms": elapsed_ms, "generated_ids": generated, "n_steps": len(commits),
            "commits": commits, "split_steps": split_steps if link is not None else None,
            "gammas": gammas}
