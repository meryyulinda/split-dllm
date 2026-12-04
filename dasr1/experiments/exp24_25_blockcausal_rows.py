"""Exp24 (Nemotron-Labs-Diffusion-8B) and Exp25 (LLaDA2.0-mini): does DASR's row
selection send fewer rows than a split that uses the model's own block cache?

Both models are block-causal (bidirectional inside a block, causal across
blocks), so a finished block's rows never change. The claim under test: the
rows a native cache-aware split sends at each forward are exactly the rows
DASR's rule S_t = R_t u L_t selects, so DASR's row selection saves nothing on
these models. Evidence collected per forward (steps.csv):
  rows_sent       rows that cross the split in the native cache-aware split
  rows_exact_dup  rows bit-identical to the row last sent for the same position
                  (the only rows DASR's exact row reuse could still skip)
  rows_near_dup   rows within 1e-3 relative max difference of that row
  window_rows     rows a split without any cache would send (prompt + all
                  generated blocks so far); measured for LLaDA2.0-mini (its
                  released loop), counted for Nemotron (its released loop caches)
and per answer (runs.csv): tokens identical to the unsplit reference, accuracy,
bytes, forwards. LLaDA2.0-mini also records, for INT8/INT4 rows, how many tokens
keep the same top-8 experts as with bf16 rows in the first forward (routing.csv).

Variants
  Nemotron (MODEL=nemotron):
    ref            released generate(), unsplit, one GPU
    split_<codec>  released generate(), split after SPLIT, rows in bf16 / INT8 / INT4
  LLaDA2.0-mini (MODEL=llada2):
    ref            released generate(), unsplit
    window         src.blockcausal_split.llada2_generate(mode="window"), unsplit
                   (checks that the copy of the released loop gives its tokens)
    cached         llada2_generate(mode="cached"), unsplit (exact prefix cache)
    window_split   window loop, split: what a split without a cache sends
    split_<codec>  cached loop, split, rows in bf16 / INT8 / INT4

Gate: a bf16 split must give the tokens of the same loop unsplit (ref for
Nemotron, cached for LLaDA2.0-mini) on every smoke-test answer, else the run stops.
Timing is not measured here (the probe synchronizes the GPUs every forward).

Settings (environment): MODEL, N (10), START (0), SPLIT, NEW_TOKENS (256),
BLOCK (32), THRESHOLD, SEED (42), CODECS ("bf16,int8_abs,int4_group"),
LLADA2_SAMPLER ("released"|"greedy"), SMOKE (1 = 2 answers of 64 tokens),
EDGE ("cuda:0"), CLOUD ("cuda:1"), OUT.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

from src.blockcausal_split import (MODEL_IDS, REVISIONS, BoundaryProbe,  # noqa: E402
                                   blockcausal_parts, llada2_generate, nemotron_chunk_hook,
                                   place_blockcausal)
from src.split_runtime import DOWN_HEADER_B, UP_HEADER_B  # noqa: E402

MODEL = os.environ.get("MODEL", "nemotron")
if MODEL not in MODEL_IDS:
    raise SystemExit(f"MODEL must be one of {sorted(MODEL_IDS)}, not {MODEL!r}")
SMOKE = os.environ.get("SMOKE", "0") == "1"
N = 2 if SMOKE else int(os.environ.get("N", 10))
START = int(os.environ.get("START", 0))
# about 20% of the depth: Nemotron 7 of 34 layers, LLaDA2.0-mini 4 of 20 (bytes do not depend on it)
SPLIT = int(os.environ.get("SPLIT", {"nemotron": 7, "llada2": 4}[MODEL]))
NEW_TOKENS = 64 if SMOKE else int(os.environ.get("NEW_TOKENS", 256))
BLOCK = int(os.environ.get("BLOCK", 32))
# model-card defaults: Nemotron threshold=0.9; LLaDA2.0-mini generate() default 0.95
THRESHOLD = float(os.environ.get("THRESHOLD", {"nemotron": 0.9, "llada2": 0.95}[MODEL]))
SEED = int(os.environ.get("SEED", 42))
CODECS = [c for c in os.environ.get("CODECS", "bf16,int8_abs,int4_group").split(",") if c]
SAMPLER = os.environ.get("LLADA2_SAMPLER", "released")
EDGE = os.environ.get("EDGE", "cuda:0")
CLOUD = os.environ.get("CLOUD", "cuda:1")
EXP = {"nemotron": "exp24_nemotron", "llada2": "exp25_llada2"}[MODEL]
OUT = Path(os.environ.get("OUT", ROOT / "outputs" / f"{EXP}_gsm8k{'_smoke' if SMOKE else ''}"))
DATA = ROOT / "data" / "gsm8k" / "test_first200.jsonl"

# GSM8K prompt and scoring: same instruction and extraction as experiments/exp10d_gsm8k_refresh.py
# (copied, because importing it loads the Dream code, which needs another transformers version)
INSTRUCTION = "Please reason step by step, and put your final answer after '####'."
NUM = r"-?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def to_number(text):
    if text is None:
        return None
    cleaned = text.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_answer(text):
    """Number after the last '####'; otherwise the last number in the text."""
    text = str(text or "")
    tagged = re.findall(r"####\s*(" + NUM + ")", text)
    if tagged:
        return to_number(tagged[-1])
    numbers = re.findall(NUM, text)
    return to_number(numbers[-1]) if numbers else None


def load_cases():
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = []
    for i, row in enumerate(rows[START:START + N]):
        cases.append({"case_id": f"gsm8k_{START + i:04d}", "prompt": row["question"].strip() + "\n" + INSTRUCTION,
                      "gold": float(row["answer"].split("####")[-1].strip().replace(",", ""))})
    return cases


# --------------------------------------------------------------------------- model
def load_model():
    """Weights on the CPU in bf16; the caller places them."""
    rev = REVISIONS[MODEL]
    tok = transformers.AutoTokenizer.from_pretrained(MODEL_IDS[MODEL], revision=rev, trust_remote_code=True)
    cls = transformers.AutoModel if MODEL == "nemotron" else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(MODEL_IDS[MODEL], revision=rev, trust_remote_code=True, dtype=torch.bfloat16)
    return model.eval(), tok


def encode(tok, prompt, device):
    msgs = [{"role": "user", "content": prompt}]
    if MODEL == "nemotron":   # model card: chat template as text, then tokenizer(text)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(text, return_tensors="pt").input_ids.to(device)
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,   # model card
                                  return_tensors="pt")
    ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
    return ids.to(device)


def run_one(model, tok, variant, ids, link=None, codec="bf16"):
    """Generated token ids (1D, CPU), forwards and per-forward link statistics."""
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if link is not None:
        link.begin(n_total=ids.shape[1] + NEW_TOKENS + 2 * BLOCK, encoding=codec,
                   record_routing=(MODEL == "llada2"))
    if MODEL == "nemotron":
        out, nfe = model.generate(ids, max_new_tokens=NEW_TOKENS, block_length=BLOCK, threshold=THRESHOLD,
                                  temperature=0.0, eos_token_id=tok.eos_token_id)
        gen = out[0, ids.shape[1]:]
    elif variant == "ref":
        gen = model.generate(inputs=ids, gen_length=NEW_TOKENS, block_length=BLOCK, steps=BLOCK,
                             temperature=0.0, threshold=THRESHOLD, eos_early_stop=False)[0]
        nfe = None
    else:
        mode = "window" if variant.startswith("window") else "cached"
        out, nfe = llada2_generate(model, ids, mode=mode, gen_length=NEW_TOKENS, block_length=BLOCK,
                                   steps=BLOCK, threshold=THRESHOLD, temperature=0.0, sampler=SAMPLER,
                                   link=link)
        gen = out[0]
    stats = link.end() if link is not None else []
    routing = dict(link.routing) if link is not None else {}
    return gen.detach().to("cpu"), nfe, stats, routing


def strip_eos(gen, tok):
    eos = tok.eos_token_id if MODEL == "nemotron" else 156892
    g = gen.tolist()
    return g[:g.index(eos) + 1] if eos in g else g


# --------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    model, tok = load_model()
    parts = blockcausal_parts(model)
    d = parts.embed.weight.shape[1]
    meta = {"model": MODEL_IDS[MODEL], "revision": REVISIONS[MODEL], "n_layers": len(parts.layers),
            "hidden": d, "split": SPLIT, "new_tokens": NEW_TOKENS, "block": BLOCK, "threshold": THRESHOLD,
            "seed": SEED, "codecs": CODECS, "sampler": SAMPLER if MODEL == "llada2" else "greedy",
            "n": len(cases), "smoke": SMOKE, "torch": torch.__version__,
            "transformers": transformers.__version__, "python": platform.python_version(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)

    if MODEL == "llada2" and SAMPLER not in {"released", "greedy"}:
        raise SystemExit(f"LLADA2_SAMPLER must be 'released' or 'greedy', not {SAMPLER!r}")
    # the released LLaDA2.0-mini generate() has no greedy option: with LLADA2_SAMPLER=greedy only
    # the copied loop runs (window vs cached vs split)
    unsplit = (["ref"] if MODEL == "nemotron"
               else (["ref"] if SAMPLER == "released" else []) + ["window", "cached"])
    split = ([] if MODEL == "nemotron" else ["window_split"]) + [f"split_{c}" for c in CODECS]
    runs, steps, routes = [], [], []
    gens, route_bf16 = {}, {}

    def record(variant, case, gen, nfe, st, t0):
        text = tok.decode(strip_eos(gen, tok), skip_special_tokens=True)
        pred = extract_answer(text)
        g = strip_eos(gen, tok)
        gens[(variant, case["case_id"])] = g
        row = {"model": MODEL, "variant": variant, "case_id": case["case_id"], "gold": case["gold"],
               "extracted": pred, "ok": pred is not None and abs(pred - case["gold"]) < 1e-6,
               "n_tokens": len(g), "nfe": nfe, "wall_s": round(time.time() - t0, 2), "text": text}
        if st:
            df = pd.DataFrame(st)
            row.update({"forwards": len(df), "rows_sent": int(df["rows_sent"].sum()),
                        "rows_exact_dup": int(df["rows_exact_dup"].sum()),
                        "rows_near_dup": int(df["rows_near_dup"].sum()),
                        "up_bytes": int(df["up_bytes"].sum()), "down_bytes": int(df["down_bytes"].sum())})
            for s in st:
                steps.append({"variant": variant, "case_id": case["case_id"],
                              **{k: s.get(k) for k in ("step", "kind", "block", "pos_lo", "pos_hi", "rows_sent",
                                                       "rows_seen_before", "rows_exact_dup", "rows_near_dup",
                                                       "up_bytes", "down_bytes", "codec")}})
        runs.append(row)
        print(f"{variant:14s} {case['case_id']} ok={row['ok']} tokens={len(g)} "
              f"rows={row.get('rows_sent', '-')} dup={row.get('rows_exact_dup', '-')}", flush=True)

    # 1) unsplit runs on the cloud GPU
    model.to(CLOUD)
    for variant in unsplit:
        for case in cases:
            t0 = time.time()
            gen, nfe, st, _ = run_one(model, tok, variant, encode(tok, case["prompt"], CLOUD))
            record(variant, case, gen, nfe, st, t0)
    torch.cuda.empty_cache()

    # 2) split runs
    edge, cloud = place_blockcausal(model, SPLIT, EDGE, CLOUD)
    link = BoundaryProbe(model, SPLIT, edge, cloud)
    if MODEL == "nemotron":
        model.register_forward_pre_hook(nemotron_chunk_hook(link), with_kwargs=True)
    exact_ref = "ref" if MODEL == "nemotron" else "cached"
    for variant in split:
        codec = "bf16" if variant == "window_split" else variant[len("split_"):]
        for case in cases:
            t0 = time.time()
            gen, nfe, st, routing = run_one(model, tok, variant, encode(tok, case["prompt"], cloud),
                                            link=link, codec=codec)
            record(variant, case, gen, nfe, st, t0)
            if routing and codec == "bf16" and variant != "window_split":
                route_bf16[case["case_id"]] = routing
            elif routing and case["case_id"] in route_bf16:
                for layer, idx in routing.items():
                    ref = route_bf16[case["case_id"]].get(layer)
                    if ref is None or ref.shape != idx.shape:
                        continue
                    same = (idx.sort(dim=-1).values == ref.sort(dim=-1).values).all(dim=-1)
                    routes.append({"variant": variant, "case_id": case["case_id"], "layer": layer,
                                   "tokens": int(same.numel()), "same_experts": int(same.sum())})
        if variant == "split_bf16":   # gate: splitting must not change the tokens
            bad = [c["case_id"] for c in cases
                   if gens[("split_bf16", c["case_id"])] != gens[(exact_ref, c["case_id"])]]
            if bad:
                pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
                pd.DataFrame(steps).to_csv(OUT / "steps.csv", index=False)
                raise SystemExit(f"GATE FAILED: split_bf16 differs from unsplit {exact_ref} on {bad}")
            print(f"gate passed: split_bf16 == unsplit {exact_ref} on all {len(cases)} answers", flush=True)
    link.remove()

    # 3) outputs
    runs_df = pd.DataFrame(runs)
    for c in cases:   # token identity with the released reference
        ref = gens.get(("ref", c["case_id"]))
        for i in runs_df.index[runs_df["case_id"] == c["case_id"]]:
            g = gens[(runs_df.at[i, "variant"], c["case_id"])]
            runs_df.at[i, "same_as_ref"] = g == ref
            runs_df.at[i, "same_as_exact_ref"] = g == gens.get((exact_ref, c["case_id"]))
    runs_df.to_csv(OUT / "runs.csv", index=False)
    steps_df = pd.DataFrame(steps)
    steps_df.to_csv(OUT / "steps.csv", index=False)
    if routes:
        pd.DataFrame(routes).to_csv(OUT / "routing.csv", index=False)

    row_b = 2 * d
    summary = []
    for variant, g in runs_df.groupby("variant", sort=False):
        s = {"variant": variant, "answers": len(g), "accuracy": float(g["ok"].mean()),
             "same_as_ref": int(g["same_as_ref"].sum()), "same_as_exact_ref": int(g["same_as_exact_ref"].sum())}
        if "forwards" in g and g["forwards"].notna().any():
            st = steps_df[steps_df["variant"] == variant]
            s.update({
                "forwards_per_answer": g["forwards"].mean(),
                "rows_per_answer": g["rows_sent"].mean(),
                "up_MB_per_answer": g["up_bytes"].mean() / 1e6,
                "exact_dup_share": g["rows_exact_dup"].sum() / max(g["rows_sent"].sum(), 1),
                "near_dup_share": g["rows_near_dup"].sum() / max(g["rows_sent"].sum(), 1),
                # DASR with exact row reuse would drop the bit-identical rows (plus a 1-bit-per-row bitmap)
                "dasr_rows_per_answer": (g["rows_sent"] - g["rows_exact_dup"]).mean(),
                # a split without any cache sends every row up to the current block's end at every forward
                "no_cache_rows_per_answer": st.groupby("case_id")["pos_hi"].sum().mean(),
                "no_cache_bf16_MB_per_answer": (st.groupby("case_id")["pos_hi"].sum().mean() * row_b
                                                + UP_HEADER_B * g["forwards"].mean()) / 1e6,
            })
        summary.append(s)
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
