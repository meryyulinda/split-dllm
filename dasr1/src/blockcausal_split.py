"""Split runtime for block-causal dLLMs (Exp24 and Exp25).

Models (pinned revisions; read and checked on 2026-12-03):
  nvidia/Nemotron-Labs-Diffusion-8B   16c67f0560b912e93e0cabb6e0c4f5c3086d95fc
  inclusionAI/LLaDA2.0-mini           dad945cac317da394b390f82c7b40691d8a881ed

Both attend bidirectionally inside a block of 32 tokens and causally across
blocks, so a finished block's keys and values never change and a prefix KV cache
is exact. What crosses the split per forward:
  Nemotron (released generate(), unchanged): the prompt once (causal prefill),
    the current block's 32 rows at every denoising step (cache read, not
    updated), and the same 32 rows once more after the block (causal pass that
    writes the cache and picks the next block's first token).
  LLaDA2.0-mini (released generate() has no cache): see llada2_generate below.

This module provides
  blockcausal_parts / place_blockcausal  modules of each model, matched by
      config.model_type (src.split_runtime.model_parts does not know them), and
      placement of layers 0..k-1 on the edge and k..L-1, norm and head on the cloud;
  BoundaryProbe  a src.fastdllm_split.KVBlockLink that, before encoding, compares
      every boundary row with the row last sent for the same position:
      rows_exact_dup = bit-identical rows (what DASR's exact row reuse could
      skip), rows_near_dup = rows within 1e-3 relative max difference. It also
      records the MoE routing (top-k experts) of the first forward of an answer;
  llada2_generate  the released LLaDA2.0-mini generate() loop
      (eos_early_stop=False) in two forms, usable on a split model.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from src.fastdllm_split import KVBlockLink

MODEL_IDS = {"nemotron": "nvidia/Nemotron-Labs-Diffusion-8B",
             "llada2": "inclusionAI/LLaDA2.0-mini"}
REVISIONS = {"nemotron": "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc",
             "llada2": "dad945cac317da394b390f82c7b40691d8a881ed"}
LLADA2_EOS_ID = 156892    # generate() defaults in modeling_llada2_moe.py (revision above)
LLADA2_MASK_ID = 156895


# --------------------------------------------------------------------------- modules
def blockcausal_parts(model):
    """Embedding, edge-side extras, decoder layers, cloud-side extras and head."""
    mt = getattr(model.config, "model_type", None)
    if mt == "nemotron_labs_diffusion":
        enc = model.encoder                          # Ministral3Model
        return SimpleNamespace(arch="nemotron", embed=enc.embed_tokens, edge_extra=[enc.rotary_emb],
                               layers=enc.layers, cloud_extra=[enc.norm], head=model.diffusion_head)
    if mt == "llada2_moe":
        base = model.model                           # LLaDA2MoeModel
        return SimpleNamespace(arch="llada2", embed=base.word_embeddings, edge_extra=[base.rotary_emb],
                               layers=base.layers, cloud_extra=[base.norm], head=model.lm_head)
    raise NotImplementedError(f"block-causal split: unknown model_type {mt!r}")


def place_blockcausal(model, split_layer, edge_device, cloud_device):
    """Layers 0..k-1 (and the embedding) on the edge, the rest on the cloud."""
    parts = blockcausal_parts(model)
    k = int(split_layer)
    if not 1 <= k < len(parts.layers):
        raise ValueError(f"split layer {k} outside 1..{len(parts.layers) - 1}")
    edge, cloud = torch.device(edge_device), torch.device(cloud_device)
    parts.embed.to(edge)
    for m in parts.edge_extra:
        m.to(edge)
    for i, layer in enumerate(parts.layers):
        layer.to(edge if i < k else cloud)
    for m in parts.cloud_extra:
        m.to(cloud)
    parts.head.to(cloud)
    return edge, cloud


# --------------------------------------------------------------------------- probe
class BoundaryProbe(KVBlockLink):
    """KVBlockLink for block-causal models, plus a per-row redundancy probe.

    The caller sets the absolute position of the first row of every forward
    with set_chunk(offset, kind, block) before the forward (Nemotron: a pre-hook
    on the model, see nemotron_chunk_hook; LLaDA2.0-mini: llada2_generate).
    """

    def __init__(self, model, split_layer, edge, cloud):
        # KVBlockLink.__init__ looks modules up with model_parts(), which knows
        # only Dream and LLaDA; the hooks below are the same ones it registers.
        self.k, self.edge, self.cloud = int(split_layer), edge, cloud
        self.parts = parts = blockcausal_parts(model)
        self.handles = [
            parts.embed.register_forward_pre_hook(self._on_step_start),
            parts.layers[self.k].register_forward_pre_hook(self._on_boundary, with_kwargs=True),
            parts.head.register_forward_hook(self._on_cloud_end),
        ]
        for layer in parts.layers[self.k + 1:]:
            self.handles.append(layer.register_forward_pre_hook(self._on_cloud_layer, with_kwargs=True))
        self.active = False
        self.wire = None
        self.codec_ctl = None
        self.routing = {}
        self._route_handles = []

    def begin(self, *, n_total, encoding="bf16", record_routing=False, **kw):
        super().begin(n_total=n_total, encoding=encoding, **kw)
        self.last = None           # (n_total, d) last raw row sent per position (edge)
        self.seen = None
        self.routing = {}
        for h in self._route_handles:
            h.remove()
        self._route_handles = []
        if record_routing:         # MoE layers on the cloud side
            for i, layer in enumerate(self.parts.layers[self.k:], start=self.k):
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if gate is not None:
                    self._route_handles.append(gate.register_forward_hook(self._route_hook(i)))

    def _route_hook(self, i):
        def hook(module, args, output):
            if self.active and self.step == 1:   # first forward of the answer only
                self.routing[i] = output[0].detach().to("cpu")      # (tokens, top_k) expert ids
        return hook

    def end(self):
        rows = super().end()
        for h in self._route_handles:
            h.remove()
        self._route_handles = []
        return rows

    def _on_boundary(self, module, args, kwargs):
        probe = None
        if self.active:
            h = args[0]
            m, d = int(h.shape[1]), int(h.shape[2])
            lo, hi = self.offset, self.offset + m
            if hi > self.n_total:
                raise ValueError(f"rows {lo}..{hi} beyond n_total={self.n_total}")
            if self.last is None:
                self.last = torch.zeros(self.n_total, d, dtype=h.dtype, device=h.device)
                self.seen = torch.zeros(self.n_total, dtype=torch.bool, device=h.device)
            rows, prev, seen = h[0], self.last[lo:hi], self.seen[lo:hi]
            same = (rows == prev).all(dim=-1) & seen
            diff = (rows.float() - prev.float()).abs().amax(dim=-1)
            rel = diff / rows.float().abs().amax(dim=-1).clamp_min(1e-6)
            near = (rel <= 1e-3) & seen
            # count before the update below: prev and seen are views of the buffers it overwrites
            probe = {"pos_lo": lo, "pos_hi": hi, "rows_seen_before": int(seen.sum()),
                     "rows_exact_dup": int(same.sum()), "rows_near_dup": int(near.sum())}
            self.last[lo:hi] = rows
            self.seen[lo:hi] = True
        out = super()._on_boundary(module, args, kwargs)
        if probe is not None:
            self.stats[-1].update(probe)
        return out


def nemotron_chunk_hook(link):
    """Pre-hook on NemotronLabsDiffusionModel: absolute offset and kind of each forward.

    generate() calls self(ids) for the prefill, self(block, past_key_values=c,
    use_cache=False) for a denoising step and self(block, past_key_values=c,
    use_cache=True) after a block; the cache holds every row before the chunk.
    """
    state = {"block": 0}

    def hook(module, args, kwargs):
        if not link.active:
            return None
        cache = kwargs.get("past_key_values")
        if cache is None:
            link.set_chunk(0, "prefill", 0)
            state["block"] = 0
        elif kwargs.get("use_cache"):
            link.set_chunk(cache.get_seq_length(), "finalize", state["block"])
            state["block"] += 1
        else:
            link.set_chunk(cache.get_seq_length(), "step", state["block"])
        return None
    return hook


# --------------------------------------------------------------------------- LLaDA2.0-mini
def _llada2_layers(model, parts, ids, pos, mask, cache):
    """LLaDA2MoeModelLM.forward without its square-mask check, which rejects a
    query shorter than the keys (any forward with a non-empty cache)."""
    h = parts.embed(ids)
    pe = model.model.rotary_emb(h, pos)
    for layer in parts.layers:
        h = layer(h, attention_mask=mask, position_ids=pos, past_key_value=cache,
                  output_attentions=False, output_router_logits=False,
                  use_cache=cache is not None, position_embeddings=pe)[0]
    h = model.model.norm(h)
    return parts.head(h).float()      # the released forward returns logits.float()


@torch.no_grad()
def llada2_generate(model, input_ids, *, mode="cached", gen_length=256, block_length=32, steps=32,
                    threshold=0.95, temperature=0.0, top_p=None, top_k=None, minimal_topk=1,
                    eos_id=LLADA2_EOS_ID, mask_id=LLADA2_MASK_ID, sampler="released", link=None):
    """The released LLaDA2MoeModelLM.generate (revision dad945c, eos_early_stop=False).

    mode="window": as released, every step runs prompt + finished blocks + the
        current block through the model (block-causal mask); nothing is cached.
    mode="cached": a prefix KV cache. The full prompt blocks are prefilled once;
        a step runs only the rows the cache lacks: the current block and, at the
        first step of a block, the block just finished (its rows with their final
        tokens), in one forward; afterwards the cache keeps only finished rows.
    sampler="released" keeps the released sampling (at this revision it draws
        with torch.multinomial even at temperature 0); "greedy" takes the argmax.
    Returns (generated token ids (1, n), number of forwards). Tokens live on the
    head's device, masks and positions on the embedding's device.
    """
    from transformers.cache_utils import DynamicCache

    if mode not in {"window", "cached"} or sampler not in {"released", "greedy"}:
        raise ValueError(f"mode={mode!r}, sampler={sampler!r}")
    parts = blockcausal_parts(model)
    tdev, edev = parts.head.weight.device, parts.embed.weight.device
    L = int(block_length)
    steps = min(steps, gen_length // minimal_topk)
    ids = input_ids.to(tdev)
    P = ids.shape[1]
    num_blocks = (P + gen_length + L - 1) // L
    total = num_blocks * L
    bmask = torch.tril(torch.ones(num_blocks, num_blocks, device=edev))
    bdm = (bmask.repeat_interleave(L, dim=0).repeat_interleave(L, dim=1)
           .unsqueeze(0).unsqueeze(0).log().to(torch.bfloat16))
    pos = torch.arange(total, device=edev).unsqueeze(0)
    x = torch.full((1, total), mask_id, dtype=torch.long, device=tdev)
    x[:, :P] = ids
    first = P // L                                   # first block that is denoised
    schedule = model._get_num_transfer_tokens(L, steps)
    cache, cached = None, 0
    nfe = 0
    if mode == "cached":
        cache = DynamicCache()
        if first > 0:
            hi = first * L
            if link is not None:
                link.set_chunk(0, "prefill", first)
            _llada2_layers(model, parts, x[:, :hi], pos[:, :hi], bdm[:, :, :hi, :hi], cache)
            nfe += 1
            cached = hi
    for nb in range(first, num_blocks):
        bs, W = nb * L, (nb + 1) * L
        for step in range(steps):
            active = x[:, bs:W] == mask_id
            if active.sum() == 0:
                break
            if mode == "window":
                if link is not None:
                    link.set_chunk(0, "window", nb)
                logits = model(x[:, :W], attention_mask=bdm[:, :, :W, :W],
                               position_ids=pos[:, :W]).logits
            else:
                lo = cached
                if link is not None:
                    link.set_chunk(lo, "step" if lo == bs else "merged", nb)
                logits = _llada2_layers(model, parts, x[:, lo:W], pos[:, lo:W],
                                        bdm[:, :, lo:W, :W], cache)
                cache.crop(bs)                       # keep finished rows only
                cached = bs
            nfe += 1
            act_logits = logits[:, -L:, :]
            if sampler == "released":
                x0, x0_p = model._sample_with_temperature_topk_topp(
                    act_logits, temperature=temperature, top_k=top_k, top_p=top_p)
            else:
                probs = torch.softmax(act_logits, dim=-1)
                x0_p, x0 = probs.max(dim=-1)
            n_tr = schedule[step].item()
            transfer = torch.zeros_like(x0, dtype=torch.bool)
            conf = torch.where(active, x0_p, -torch.inf)
            high = conf[0] > threshold
            if high.sum().item() >= n_tr:
                transfer[0] = high
            else:
                _, idx = torch.topk(conf[0], k=min(n_tr, active.sum().item()))
                transfer[0, idx] = True
            if transfer.any():
                blk = x[:, bs:W]
                blk[transfer] = x0[transfer]
                x[:, bs:W] = blk
        if eos_id is not None and (x[0, P:W] == eos_id).any():
            break
    gen = x[:, :P + gen_length]
    eos_pos = (gen[0][P:] == eos_id).nonzero(as_tuple=True)[0]
    n = eos_pos[0].item() if len(eos_pos) > 0 else gen_length
    return gen[:, P:P + n + 1], nfe
