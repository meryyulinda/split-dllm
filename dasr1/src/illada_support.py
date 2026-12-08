"""iLLaDA-8B-Instruct (GSAI-ML, 2026) for the DASR prototype runs (RQ6, Exp11 / Exp13).

iLLaDA is a masked diffusion LM with FULLY BIDIRECTIONAL attention, like LLaDA, but with its
own Hugging Face-style model code (modeling_illada.py: model.embed_tokens, model.layers with
self_attn.{q,k,v,o}_proj, mlp, input_layernorm, post_attention_layernorm; model.norm,
lm_head tied to the embedding; RoPE from model.rotary_emb passed to every layer as
position_embeddings; 8 key/value heads). Its authors state that it reuses LLaDA's inference
code with mask_id = 5, so:

  * sampler: LLaDA's official sampler (src/llada_cache_ext.llada_generate, arch="illada":
    semi-autoregressive blocks, low-confidence remasking, T = 0, mask id 5); no logit shift
    (position i is read from row i), so no prompt-tail correction;
  * dLLM-Cache: the official hook for Hugging Face-style layers, i.e. the Dream hook
    (dllm_cache/hooks/cache_hook_Dream.py on "model.layers"). It reads only attributes
    iLLaDA's layers have (check_dream_hook_compat) and receives iLLaDA's position_embeddings,
    but it hard-codes Dream's key width when it refreshes a few answer rows
    (``expand(-1, -1, dim // 7)``: 3584 // 7 = 512 = Dream's 4 KV heads x 128). iLLaDA's keys
    are 1024 wide (8 x 128) and 4096 // 7 = 585, so that path would update only part of each
    refreshed key. illada_cache_api() loads the official hook source as a separate module with
    that one expression replaced by the cached keys' own width; nothing else changes. The
    hook is checked by Exp11's C0 variant: refreshing everything at every step must reproduce
    the uncached answer;
  * Fast-dLLM: enable_dual_cache() gives the model the call convention of Fast-dLLM's
    LLaDA model (model(x, use_cache=...), model(block, past_key_values=..., use_cache=True,
    replace_position=mask)): a full forward returns every layer's keys/values; an in-block
    forward writes the block's keys/values into the cache at the block's positions and
    attends to the whole cached sequence (DualCache), with the block's absolute RoPE
    positions. Every layer is still called as a module, so the split hooks work unchanged.

The model code is executed from the Hub with trust_remote_code, pinned to a reviewed revision.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ILLADA_MODEL_NAME = "GSAI-ML/iLLaDA-8B-Instruct"
ILLADA_REVISION = "5769f049224b2cff61106ebce0429ede5deeb434"   # reviewed modeling_illada.py
ILLADA_MASK_ID = 5          # <[MASK]>; README of ML-GSAI/LLaDA: "set mask_id=5"
ILLADA_EOS_ID = 2           # <[EOS]>
ILLADA_PAD_ID = 1           # <[PAD]>
ILLADA_HOOK_MODULE = "dasr_illada_cache_hook"   # official Dream hook, key width fixed


def is_illada(model):
    return getattr(getattr(model, "config", None), "model_type", None) == "illada"


def load_illada_tokenizer(model_name=ILLADA_MODEL_NAME, revision=ILLADA_REVISION):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision, trust_remote_code=True)
    if getattr(tok, "chat_template", None) is None:
        # the template ships as chat_template.jinja, which older transformers do not read
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(model_name, "chat_template.jinja", revision=revision)) as f:
            tok.chat_template = f.read()
    return tok


def load_illada_model(model_name=ILLADA_MODEL_NAME, device="cuda", revision=ILLADA_REVISION):
    from transformers import AutoModel
    tok = load_illada_tokenizer(model_name, revision)
    model = AutoModel.from_pretrained(model_name, revision=revision, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if not is_illada(model):
        raise RuntimeError(f"{model_name}@{revision} is not an iLLaDA checkpoint")
    return model.to(device).eval(), tok


def illada_special_ids(tokenizer):
    """(mask id, ids that count as 'no content'), as llada_special_ids does for LLaDA."""
    non_content = {ILLADA_EOS_ID, ILLADA_PAD_ID}
    for value in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        if isinstance(value, int):
            non_content.add(value)
    non_content.discard(ILLADA_MASK_ID)
    return ILLADA_MASK_ID, non_content


# ------------------------------------------------------------------ dLLM-Cache (Dream hook)
HOOK_ATTRS = ("layer_idx", "num_heads", "head_dim", "num_key_value_heads",
              "num_key_value_groups", "attention_dropout", "hidden_size",
              "q_proj", "k_proj", "v_proj", "o_proj")


def check_dream_hook_compat(model):
    """The official Dream hook reads these attention attributes and the layer's
    input_layernorm / post_attention_layernorm / mlp; fail early if any is missing."""
    for i, layer in enumerate(model.model.layers):
        missing = [a for a in HOOK_ATTRS if not hasattr(layer.self_attn, a)]
        missing += [a for a in ("input_layernorm", "post_attention_layernorm", "mlp")
                    if not hasattr(layer, a)]
        if missing:
            raise RuntimeError(f"iLLaDA layer {i} lacks {missing} (needed by the dLLM-Cache hook)")
        if layer.self_attn.layer_idx != i:
            raise RuntimeError(f"iLLaDA layer {i} has layer_idx {layer.self_attn.layer_idx}")
    return model


def illada_cache_hook_module():
    """The official dLLM-Cache Dream hook, loaded under ILLADA_HOOK_MODULE with Dream's
    hard-coded key width (dim // 7) replaced by the width of the cached keys."""
    if ILLADA_HOOK_MODULE in sys.modules:
        return sys.modules[ILLADA_HOOK_MODULE]
    import dllm_cache.hooks.cache_hook_Dream as dream_hook   # official repo on sys.path
    src = Path(dream_hook.__file__).read_text()
    old = "index=index.unsqueeze(-1).expand(-1, -1, dim // 7)"
    new = 'index=index.unsqueeze(-1).expand(-1, -1, kv_cache_gen["k"].shape[-1])'
    if src.count(old) != 2 or "dim // 7" in src.replace(old, ""):
        raise RuntimeError(f"{dream_hook.__file__} differs from the reviewed dLLM-Cache hook "
                           f"(expected 2 x {old!r}); re-check the iLLaDA port")
    mod = types.ModuleType(ILLADA_HOOK_MODULE)
    mod.__file__ = dream_hook.__file__
    exec(compile(src.replace(old, new), f"{dream_hook.__file__} [iLLaDA key width]", "exec"),
         mod.__dict__)
    sys.modules[ILLADA_HOOK_MODULE] = mod
    return mod


def illada_cache_api():
    """(dLLMCache, dLLMCacheConfig, register, logout) for iLLaDA; same shape as the Dream
    API from exp9b.import_official() (call that first: it puts the official repo on
    sys.path)."""
    from dllm_cache.cache import dLLMCache, dLLMCacheConfig
    mod = illada_cache_hook_module()
    return dLLMCache, dLLMCacheConfig, mod.register_cache_Dream, mod.logout_cache_Dream


# ------------------------------------------------------------------ Fast-dLLM DualCache
def _kv_layer_forward(self, hidden_states, attention_mask=None, output_attentions=False,
                      position_embeddings=None, layer_past=None, replace_position=None,
                      use_cache=False, **_):
    """iLLaDA decoder layer with Fast-dLLM's DualCache semantics (see module docstring).
    Without layer_past it computes exactly what ILLaDADecoderLayer computes (SDPA, no mask,
    not causal) and, with use_cache, also returns the layer's keys/values."""
    residual = hidden_states
    h = self.input_layernorm(hidden_states)
    attn = self.self_attn
    bsz, q_len, _ = h.shape
    q, k, v = attn._project_qkv(h, position_embeddings)   # k, v already repeated to all heads
    if layer_past is not None:
        if replace_position is None:
            raise ValueError("an in-block forward needs replace_position")
        pk, pv = layer_past
        idx = replace_position[0].to(pk.device).nonzero().squeeze(1)
        if idx.numel() != q_len:
            raise ValueError(f"replace_position marks {idx.numel()} rows, the chunk has {q_len}")
        pk[:, :, idx] = k          # in place, as Fast-dLLM's DualCache does
        pv[:, :, idx] = v
        k, v = pk, pv
    # as ILLaDASdpaAttention with attention_mask=None (no .contiguous() on q, k, v)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
    out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
    h = residual + attn.resid_dropout(attn.o_proj(out))
    residual = h
    h = residual + self.mlp(self.post_attention_layernorm(h))
    present = layer_past if layer_past is not None else ((k, v) if use_cache else None)
    return (h, present)


def _kv_model_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                      past_key_values=None, use_cache=False, replace_position=None, **_):
    """ILLaDAForCausalLM.forward with Fast-dLLM's LLaDA call convention."""
    if attention_mask is not None:
        raise ValueError("the DualCache path runs a single unpadded sequence (no attention mask)")
    base = self.model
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    h = base.embed_tokens(input_ids)          # module call: the split's step-start hook runs
    bsz, seq, _ = h.shape
    if past_key_values is not None:
        if replace_position is None:
            raise ValueError("past_key_values without replace_position")
        pos = replace_position[0].to(h.device).nonzero().squeeze(1).unsqueeze(0)
    elif position_ids is not None:
        pos = position_ids.to(h.device)
    else:
        pos = torch.arange(seq, device=h.device).unsqueeze(0)
    pos = pos.expand(bsz, -1)
    pe = base.rotary_emb(h, pos)
    presents = []
    for i, layer in enumerate(base.layers):
        out = layer(h, position_embeddings=pe,
                    layer_past=None if past_key_values is None else past_key_values[i],
                    replace_position=replace_position, use_cache=use_cache)
        h = out[0]
        presents.append(out[1])
    h = base.norm(h)
    logits = self.lm_head(h)
    return SimpleNamespace(logits=logits,
                           past_key_values=(presents if (use_cache or past_key_values is not None)
                                            else None))


def enable_dual_cache(model):
    """Give an iLLaDA model Fast-dLLM's DualCache call convention (in place)."""
    if not is_illada(model):
        raise ValueError("enable_dual_cache expects an iLLaDA model")
    for layer in model.model.layers:
        layer.forward = types.MethodType(_kv_layer_forward, layer)
    model.forward = types.MethodType(_kv_model_forward, model)
    model._dasr_dual_cache = True
    return model


def load_illada_fastdllm(model_name=ILLADA_MODEL_NAME, device="cuda", revision=ILLADA_REVISION):
    model, tok = load_illada_model(model_name, device, revision)
    return enable_dual_cache(model), tok


# ------------------------------------------------------------------ official iLLaDA decoding
# iLLaDA-8B-Instruct is fine-tuned for variable-length generation. Its official GSM8K decoding
# (ML-GSAI/LLaDA eval_illada.sh, gsm8k_cot_reasoning: var=True, gen_length=2048,
# block_length=32, steps=32, end_think_logit_boost=100, end_think_boost_power=3) runs LLaDA's
# sampler on ONE block of 32 masks appended to the text so far (no masks for later blocks),
# one token per step by low confidence, stops when the end-of-sequence token appears, and
# raises the logit of the next "</think>" token as the answer grows (generate.py,
# apply_end_think_logit_boost). We reproduce that here for both backends.
ILLADA_BLOCK = 32
ILLADA_MAX_TOKENS = 2048
ILLADA_END_THINK_BOOST = 100.0
ILLADA_END_THINK_POWER = 3.0
END_THINK_TEXT = "</think>"


def end_think_ids(tokenizer):
    return tokenizer.encode(END_THINK_TEXT, add_special_tokens=False)


def end_think_boost(logits, x, lo, cand_mask, context_start, total_gen_length, seq_ids,
                    boost=ILLADA_END_THINK_BOOST, power=ILLADA_END_THINK_POWER):
    """apply_end_think_logit_boost of the official generate.py. ``logits`` holds the rows
    x[:, lo:lo + logits.shape[1]]; ``cand_mask`` marks (absolute positions of x) the masked
    positions of the current block. Returns new logits (the input is not changed)."""
    if boost <= 0 or not seq_ids or total_gen_length <= 0:
        return logits
    if any(t < 0 or t >= logits.shape[-1] for t in seq_ids):
        return logits
    seq = torch.tensor(seq_ids, dtype=torch.long, device=x.device)
    out = logits.clone()
    for b in range(x.shape[0]):
        toks = x[b]
        tail = toks[context_start:]
        if tail.numel() >= seq.numel() and bool(
                (tail.unfold(0, seq.numel(), 1) == seq).all(-1).any()):
            continue          # "</think>" already written (one vectorized check)
        cand = torch.nonzero(cand_mask[b], as_tuple=False).flatten()
        if cand.numel() == 0:
            continue
        pos = int(cand[0])
        progress = min(max((pos - context_start + 1) / float(total_gen_length), 0.0), 1.0)
        add = boost * progress ** power
        token_id = seq_ids[0]
        for k in range(min(seq.numel() - 1, pos - context_start), 0, -1):
            if torch.equal(toks[pos - k:pos], seq[:k]):
                token_id = seq_ids[k]
                break
        out[b, pos - lo, token_id] += add
    return out


def _merge_refresh(parts, step_offsets):
    if not parts or parts[0] is None:
        return None
    m = {"policy": parts[0]["policy"]}
    for k in ("decided_steps", "gen_refreshes", "prompt_refreshes", "content_commits",
              "eos_commits", "frontier_eos_commits"):
        m[k] = sum(p[k] for p in parts)
    m["gen_refresh_frac"] = m["gen_refreshes"] / m["decided_steps"] if m["decided_steps"] else None
    m["prompt_refresh_frac"] = (m["prompt_refreshes"] / m["decided_steps"]
                                if m["decided_steps"] else None)
    reasons = {}
    for p in parts:
        for r, c in p["refresh_reasons"].items():
            reasons[r] = reasons.get(r, 0) + c
    m["refresh_reasons"] = reasons
    for k in ("gen_refresh_steps", "prompt_refresh_steps"):
        m[k] = [s + off for p, off in zip(parts, step_offsets) for s in p[k]]
    return m


def illada_var_generate(model, tokenizer, ids, mask, new_tokens, steps, seed, *,
                        block_length=ILLADA_BLOCK, end_think_boost_value=ILLADA_END_THINK_BOOST,
                        end_think_power=ILLADA_END_THINK_POWER, **kw):
    """iLLaDA's official variable-length decoding with LLaDA's sampler (dLLM-Cache backend).

    ``new_tokens`` = the maximum answer length (official: 2048); ``steps`` = steps for that
    maximum (official: one per token, steps = new_tokens). Every block is one call of
    llada_generate on prompt + finished blocks: the dLLM-Cache session and the split link
    restart at each block (the sequence grows, so the cached prompt is the prompt plus the
    finished blocks, and the current block is the answer part). Stops after the block that
    contains the end-of-sequence token. Returns llada_generate's keys, merged over blocks:
    generated_ids up to and including the first EOS; history, commits, refresh and
    split_steps with steps (and positions) counted over the whole answer.
    """
    from src.llada_cache_ext import llada_generate
    if new_tokens % block_length or (steps * block_length) % new_tokens:
        raise ValueError("new_tokens must be a multiple of block_length, and steps must give "
                         "a whole number of steps per block")
    spb = steps * block_length // new_tokens
    kw = dict(kw, arch="illada")
    dev = torch.device(kw["device"]) if kw.get("device") is not None else ids.device
    seq_ids = end_think_ids(tokenizer)
    plen0 = int(ids.shape[1])

    def hook(logits, x, plen):
        cand = x == ILLADA_MASK_ID
        cand[:, :plen] = False
        return end_think_boost(logits, x, 0, cand, plen0, new_tokens, seq_ids,
                               end_think_boost_value, end_think_power)

    cur = ids.to(dev)
    gen, hist, commits, refresh, offs, split, ms = [], [], [], [], [], [], 0.0
    hist_ok = True
    for b in range(new_tokens // block_length):
        step0 = b * spb
        r = llada_generate(model, tokenizer, cur, None, block_length, spb, seed,
                           block_length=block_length, logits_hook=hook, **kw)
        ms += r["ms"]
        blk = r["generated_ids"]
        gen.append(blk)
        if r["history"] is None:
            hist_ok = False
        else:
            hist.extend(r["history"])
        for c in r["commits"]:
            commits.append(dict(c, step=c["step"] + step0, pos=c["pos"] + b * block_length))
        refresh.append(r["refresh"])
        offs.append(step0)
        if r["split_steps"]:
            for st in r["split_steps"]:
                split.append(dict(st, step=st.get("step", 0) + step0, block=b,
                                  seq_rows=int(cur.shape[1]) + block_length))
        cur = torch.cat([cur, blk.to(dev).unsqueeze(0)], dim=1)
        if bool((blk == ILLADA_EOS_ID).any()):
            break
    generated = torch.cat(gen)
    eos = (generated == ILLADA_EOS_ID).nonzero()
    if eos.numel():
        generated = generated[:int(eos[0]) + 1]
    return {"ms": ms, "generated_ids": generated, "history": hist if hist_ok else None,
            "commits": commits, "refresh": _merge_refresh(refresh, offs),
            "split_steps": split if split else None, "n_blocks": len(gen)}
