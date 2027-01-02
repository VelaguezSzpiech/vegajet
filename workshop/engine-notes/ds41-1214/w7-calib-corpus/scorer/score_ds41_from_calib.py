#!/usr/bin/env python3
# Router-only, token-calibrated RAZOR expert scorer for DeepSeek-V4.1-Flash-1214.
#
# Writes `model.vjscore` (same schema as the w2 scorer's `vj-expert-score` v1, consumed by
# `vj_fp8_pack --expert-keep-list`) plus a sidecar `<out>.meta.json` that records how it was produced.
#
# Inputs:
#   --tokens    calib_tokens.npy   int32 token ids of the calibration corpus (built by tools/build_corpus.py)
#   --domains   calib_domains.npy  uint8 domain id per token (0..4, aligned with --tokens)
#   MODEL_DIR   the checkpoint directory (safetensors shards, model.safetensors.index.json, config.json)
#
# What is scored, per routed block L and expert e:
#   gate mass    how much routing weight e receives on the corpus, measured per domain and then averaged with
#                equal domain weights (balanced 20% each). Router = checkpoint's own gate.weight, scoring_func,
#                correction bias (noaux_tc), top_k.
#   energy       sqrt(||w1||_F^2 * ||w3||_F^2 * ||w2||_F^2): how far the expert can move the residual stream.
#                For packed FP4 with E8M0 block scales this is exact: sum over blocks of 2^(2(s-127)) * sum(mag^2).
#   score        gate_mass * (energy / max_energy) ** energy_weight, kept in descending order.
#
# PROXY (stated, not hidden): the hidden states that feed the router are the corpus token embeddings passed through
# the layer's own ffn_norm (RMS-normalised, scaled by ffn_norm.weight). Running the 1214 forward pass to capture real
# hidden states needs the model in memory and is out of scope for this offline CPU tool, so the router sees the
# embedding geometry, not the post-attention residual of each layer. The output says so in `mode` and in the meta file.
#
# Memory: safetensors headers are read once; payload bytes are read per tensor, one shard at a time, in shard order.
# Only small tensors (gates, biases, norms) and unique-token embedding rows are kept in RAM.
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import resource
import struct
import sys
import time

import numpy as np

DEFAULT_DOMAIN_NAMES = ["repo_coding", "terminal_devops", "math_reasoning", "tool_json", "general_prose"]
E8M0_OK = ("F8_E8M0", "E8M0")
FP4_DTYPES = ("I8", "U8", "F4_E2M1", "F4", "FP4", "MXFP4")
# |E2M1| squared for the 3-bit magnitude code; the sign bit does not change a square.
FP4_SQ = np.array([0.0, 0.25, 1.0, 2.25, 4.0, 9.0, 16.0, 36.0], dtype=np.float32)
# Lookup: one packed byte holds two FP4 codes (low nibble first); table gives mag^2 sum of both nibbles.
BYTE_FP4_SQ = (FP4_SQ[np.arange(256) & 7] + FP4_SQ[(np.arange(256) >> 4) & 7]).astype(np.float32)

EXPERT_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
GATE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.gate\.weight$")
NORM_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn_norm|post_attention_layernorm)\.weight$")
BIAS_NAMES = ("gate.e_score_correction_bias", "gate.bias")  # 1214 uses gate.bias; never bias_vl
EMBED_RE = re.compile(r"(?:^|\.)(?:embed|embed_tokens)\.weight$")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------ safetensors header index
class Index:
    """Header-only view of a safetensors shard set. Tensor payloads are read on demand."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.t: dict[str, dict] = {}
        need: dict[str, int] = {}
        for path in sorted(glob.glob(os.path.join(root, "*.safetensors"))):
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            base = 8 + n
            for name, e in header.items():
                if name == "__metadata__":
                    continue
                begin, end = e["data_offsets"]
                self.t[name] = {"path": path, "begin": base + begin, "end": base + end,
                                "dtype": e["dtype"], "shape": list(e["shape"]), "shard": os.path.basename(path)}
                need[os.path.basename(path)] = max(need.get(os.path.basename(path), 0), base + end)
        if not self.t:
            raise SystemExit(f"score: no safetensors tensors under {root}")
        # a shard still being downloaded has a full header but a short body: refuse it rather than misread
        self.truncated = {}
        for shard, nd in need.items():
            size = os.path.getsize(os.path.join(root, shard))
            if size < nd:
                self.truncated[shard] = {"bytes_on_disk": size, "bytes_needed": nd}

    def read(self, name: str, row_start: int = 0, row_count: int | None = None) -> bytes:
        e = self.t[name]
        R = e["shape"][0] if e["shape"] else 1
        nbytes = e["end"] - e["begin"]
        if row_count is None:
            off, length = e["begin"], nbytes
        else:
            rb = nbytes // R
            off, length = e["begin"] + row_start * rb, row_count * rb
        with open(e["path"], "rb") as f:
            f.seek(off)
            return f.read(length)

    def scale_for(self, name: str) -> str | None:
        stem = name[: -len(".weight")] if name.endswith(".weight") else name
        for cand in (name + "_scale_inv", name + ".scale", name + ".weight_scale_inv", stem + ".scale",
                     name + "_scale", name + ".weight_scale"):
            if cand in self.t:
                return cand
        return None


# ------------------------------------------------------------------------------------ decoders
def decode_float(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape).copy()
    if dtype in ("F8_E4M3", "F8_E4M3FN", "E4M3"):
        b = np.frombuffer(raw, np.uint8)
        exp = ((b >> 3) & 0x0F).astype(np.int32)
        man = (b & 0x07).astype(np.float32)
        v = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7)).astype(np.float32)
        return np.where(b & 0x80, -v, v).reshape(shape)
    raise SystemExit(f"score: unsupported dense dtype {dtype}")


def decode_scale(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype in E8M0_OK:
        return np.ldexp(np.float64(1.0), np.frombuffer(raw, np.uint8).astype(np.int32) - 127).reshape(shape)
    return decode_float(raw, dtype, shape).astype(np.float64)


def fp4_sumsq(ix: Index, name: str) -> float:
    """Exact sum of squares of a packed-FP4 (or any block-scaled) matrix without dequantising it."""
    e = ix.t[name]
    R = e["shape"][0]
    raw = ix.read(name)
    scale_name = ix.scale_for(name)
    if e["dtype"] in FP4_DTYPES:
        bytes_per_row = len(raw) // R
        arr = np.frombuffer(raw, np.uint8).reshape(R, bytes_per_row)
        if scale_name is None:
            return float(BYTE_FP4_SQ[arr].sum(dtype=np.float64))
        se = ix.t[scale_name]
        s = np.frombuffer(ix.read(scale_name), np.uint8).reshape(se["shape"])
        nb = s.shape[1]
        if bytes_per_row % nb:
            raise SystemExit(f"score: {name}: {bytes_per_row} bytes/row not divisible by {nb} scale blocks")
        block = bytes_per_row // nb  # bytes per block; a block is 2*block FP4 elements
        blk = BYTE_FP4_SQ[arr].reshape(R, nb, block).sum(axis=2, dtype=np.float64)
        if np.any(s == 255):
            raise SystemExit(f"score: {name}: NaN E8M0 scale encountered")
        return float(np.sum(blk * np.power(2.0, 2.0 * (s.astype(np.float64) - 127.0))))
    # dense or FP8 with optional block scale_inv: decode, apply block scale, square.
    vals = decode_float(raw, e["dtype"], e["shape"]).astype(np.float64)
    if scale_name is not None:
        se = ix.t[scale_name]
        sc = decode_scale(ix.read(scale_name), se["dtype"], se["shape"])
        br, bc = max(1, R // se["shape"][0]), max(1, e["shape"][1] // se["shape"][1])
        sc = np.repeat(np.repeat(sc, br, axis=0), bc, axis=1)[:R, : e["shape"][1]]
        vals = vals * sc
    return float(np.sum(vals * vals))


# ------------------------------------------------------------------------------ scoring pieces
def activation(logits: np.ndarray, scoring: str) -> np.ndarray:
    if scoring == "sqrtsoftplus":
        return np.sqrt(np.logaddexp(0.0, logits))
    if scoring == "softplus":
        return np.logaddexp(0.0, logits)
    if scoring == "sigmoid":
        return 1.0 / (1.0 + np.exp(-logits))
    if scoring == "softmax":
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)
    raise SystemExit(f"score: unsupported scoring_func {scoring!r}")


def parse_fraction(text: str, n: int) -> int:
    a, _, b = text.partition("/")
    val = float(a) / float(b) if b else float(a)
    return int(round(val * n))


def validate_only(ix: Index, root: str, n_expert: int, top_k: int, hidden: int) -> int:
    """Completeness and layout report for the shards on disk. Reads one expert matrix per block."""
    idx_path = os.path.join(root, "model.safetensors.index.json")
    declared = json.load(open(idx_path))["weight_map"] if os.path.exists(idx_path) else {}
    present_shards = {e["shard"] for e in ix.t.values()}
    missing_shards = sorted(set(declared.values()) - present_shards)
    blocks = {}
    for name in ix.t:
        m = EXPERT_RE.search(name)
        if m:
            L, ex, leaf = int(m.group(1)), int(m.group(2)), m.group(3)
            blocks.setdefault(L, {"experts": {}, "gate": None, "bias": None, "norm": None})
            blocks[L]["experts"].setdefault(ex, set()).add(leaf)
    for name in ix.t:
        m = GATE_RE.search(name)
        if m:
            blocks.setdefault(int(m.group(1)), {"experts": {}, "gate": None, "bias": None, "norm": None})["gate"] = ix.t[name]["shape"]
        m = NORM_RE.search(name)
        if m and int(m.group(1)) in blocks:
            blocks[int(m.group(1))]["norm"] = True
    embed = [n for n in ix.t if EMBED_RE.search(n) and "engram" not in n and "vision" not in n]
    rep, complete, expert_bytes = {}, [], 0
    for L in sorted(blocks):
        b = blocks[L]
        ok_experts = len(b["experts"]) == n_expert and all(v == {"w1", "w2", "w3"} for v in b["experts"].values())
        ok_gate = b["gate"] is not None and b["gate"][0] == n_expert
        rep[L] = {"experts_found": len(b["experts"]), "experts_complete": ok_experts, "router": ok_gate,
                  "norm": bool(b["norm"])}
        touched = {ix.t[n]["shard"] for n in ix.t if re.search(rf"(?:^|\.)layers\.{L}\.(?:ffn|mlp)\.", n)}
        if ok_experts and ok_gate and not (touched & set(ix.truncated)):
            complete.append(L)
    for L in complete[:1]:
        # one expert per block, sanity: decodes and has positive energy
        name = next(n for n in ix.t if re.search(rf"(?:^|\.)layers\.{L}\.(?:ffn|mlp)\.experts\.0\.w1\.weight$", n))
        t0 = time.time()
        val = fp4_sumsq(ix, name)
        rep[L]["sample_w1_sumsq"] = val
        rep[L]["sample_seconds"] = round(time.time() - t0, 3)
    for n in ix.t:
        if EXPERT_RE.search(n):
            expert_bytes += ix.t[n]["end"] - ix.t[n]["begin"]
    out = {"truncated_shards": ix.truncated, "checkpoint": os.path.basename(os.path.normpath(root)), "embed": embed, "embed_shape": ix.t[embed[0]]["shape"] if embed else None,
           "config": {"n_expert": n_expert, "top_k": top_k, "hidden": hidden},
           "shards_present": len(present_shards), "shards_declared": len(set(declared.values())) or None,
           "shards_missing": missing_shards, "blocks_seen": len(blocks), "blocks_complete": len(complete),
           "expert_bytes_present_gb": round(expert_bytes / 1e9, 2), "per_block": rep}
    declared_blocks = sorted({int(m.group(1)) for n in declared if (m := EXPERT_RE.search(n))})
    out["blocks_declared"] = len(declared_blocks)
    out["blocks_missing"] = sorted(set(declared_blocks) - set(complete))
    print(json.dumps(out, indent=1, default=str))
    return 0 if declared_blocks and not out["blocks_missing"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="router-only token-calibrated RAZOR expert scorer (DS-V4.1-1214)")
    ap.add_argument("model", help="checkpoint directory (safetensors + config.json)")
    ap.add_argument("--tokens", required=True, help="calib_tokens.npy (int32 token ids)")
    ap.add_argument("--domains", required=True, help="calib_domains.npy (uint8 domain id per token)")
    ap.add_argument("--domain-names", default=",".join(DEFAULT_DOMAIN_NAMES))
    ap.add_argument("--domain-weights", default="", help="comma list name=weight; default equal (balanced)")
    ap.add_argument("--out", default="model.vjscore")
    ap.add_argument("--keep", default="", help="comma list of experts kept per block, e.g. 160,192 (one output each)")
    ap.add_argument("--keep-fraction", default="", help="comma list of fractions kept, e.g. 5/12,1/2 (one output each)")
    ap.add_argument("--energy-weight", type=float, default=1.0, help="exponent on normalised energy (0 = gate only)")
    ap.add_argument("--oov", choices=["drop", "mod"], default="drop",
                    help="token ids >= embedding rows: drop them, or fold with id %% rows (tiny fixtures only)")
    ap.add_argument("--chunk", type=int, default=4096, help="tokens per routing chunk")
    ap.add_argument("--layers", default="", help="comma list of block indices to score (default all with experts)")
    ap.add_argument("--meta-out", default="")
    ap.add_argument("--validate-only", action="store_true",
                    help="report which blocks are complete in the shards present; reads one expert per block only")
    args = ap.parse_args()

    t0 = time.time()
    ix = Index(args.model)
    cfg_path = os.path.join(args.model, "config.json")
    cfg_all = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    cfg = cfg_all.get("text_config", cfg_all)
    n_expert = int(cfg.get("n_routed_experts") or cfg.get("num_experts") or 0)
    top_k = int(cfg.get("num_experts_per_tok", 6))
    hidden = int(cfg.get("hidden_size", 0))
    scoring = cfg.get("scoring_func", "softmax")
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    if not n_expert or not hidden:
        raise SystemExit("score: config.json does not declare n_routed_experts and hidden_size")

    if args.validate_only:
        return validate_only(ix, args.model, n_expert, top_k, hidden)
    # only shards holding tensors of the selected blocks matter; others may still be downloading
    sel_layers = {int(m.group(1)) for n in ix.t if (m := EXPERT_RE.search(n))}
    if args.layers:
        sel_layers = {int(x) for x in args.layers.split(",") if x.strip()}
    needed = {ix.t[n]["shard"] for n in ix.t
              if any(re.search(rf"(?:^|\.)layers\.{L}\.(?:ffn|mlp)\.", n) for L in sel_layers)}
    blocking = {k: v for k, v in ix.truncated.items() if k in needed}
    if blocking:
        raise SystemExit("score: shards needed for the selected blocks are incomplete (still downloading?): " + json.dumps(blocking))

    # ---- corpus
    tokens = np.load(args.tokens).astype(np.int64)
    dom = np.load(args.domains).astype(np.int64)
    if tokens.shape != dom.shape:
        raise SystemExit("score: tokens and domains are not aligned")
    names = [s.strip() for s in args.domain_names.split(",") if s.strip()]
    if dom.max() >= len(names):
        raise SystemExit("score: domain id outside --domain-names")
    weights = np.ones(len(names))
    if args.domain_weights:
        for item in args.domain_weights.split(","):
            k, _, v = item.partition("=")
            weights[names.index(k.strip())] = float(v)

    # ---- embedding rows for the corpus's unique tokens
    embed = next((n for n in sorted(ix.t) if EMBED_RE.search(n) and "engram" not in n and "vision" not in n), None)
    if embed is None:
        raise SystemExit("score: no token embedding tensor found")
    e_shape = ix.t[embed]["shape"]
    rows_total = e_shape[0]
    if args.oov == "mod":
        tokens = tokens % rows_total
        keep_mask = np.ones(tokens.size, dtype=bool)
    else:
        keep_mask = tokens < rows_total
    dropped = int((~keep_mask).sum())
    tok_k, dom_k = tokens[keep_mask], dom[keep_mask]
    uniq, inv = np.unique(tok_k, return_inverse=True)
    E_rows = np.zeros((uniq.size, hidden), dtype=np.float32)
    emb_raw_scale = ix.scale_for(embed)
    if ix.t[embed]["dtype"] in ("BF16", "F16", "F32"):
        for j, r in enumerate(uniq):
            E_rows[j] = decode_float(ix.read(embed, int(r), 1), ix.t[embed]["dtype"], [hidden])
    else:
        full_scale = None
        if emb_raw_scale is not None:
            full_scale = decode_scale(ix.read(emb_raw_scale), ix.t[emb_raw_scale]["dtype"], ix.t[emb_raw_scale]["shape"])
            sbr = max(1, rows_total // full_scale.shape[0])
            sbc = max(1, hidden // full_scale.shape[1])
        for j, r in enumerate(uniq):
            row = decode_float(ix.read(embed, int(r), 1), ix.t[embed]["dtype"], [hidden]).reshape(-1)
            if full_scale is not None:
                row = row * np.repeat(full_scale[int(r) // sbr], sbc)[:hidden].astype(np.float32)
            E_rows[j] = row
    log(f"score: corpus {tokens.size} tokens, dropped OOV {dropped}, unique ids {uniq.size}, embed rows {rows_total}")

    # ---- blocks with a router and routed experts
    layers_with_experts = sorted({int(m.group(1)) for n in ix.t if (m := EXPERT_RE.search(n))})
    if args.layers:
        wanted = {int(x) for x in args.layers.split(",") if x.strip()}
        layers_with_experts = [l for l in layers_with_experts if l in wanted]

    gates: dict[int, np.ndarray] = {}
    biases: dict[int, np.ndarray] = {}
    norms: dict[int, np.ndarray] = {}
    sumsq: dict[tuple[int, int, str], float] = {}
    gate_names: dict[int, str] = {}

    # ---- stream one shard at a time: router, bias, norm and expert sums of squares
    shards = sorted({e["shard"] for e in ix.t.values()})
    for si, shard in enumerate(shards, 1):
        t_shard = time.time()
        for name in sorted(n for n, e in ix.t.items() if e["shard"] == shard):
            m = EXPERT_RE.search(name)
            if m:
                L, ex, leaf = int(m.group(1)), int(m.group(2)), m.group(3)
                if L in layers_with_experts:
                    sumsq[(L, ex, leaf)] = fp4_sumsq(ix, name)
                continue
            m = GATE_RE.search(name)
            if m and int(m.group(1)) in layers_with_experts:
                L = int(m.group(1))
                gate_names[L] = name
                gates[L] = decode_float(ix.read(name), ix.t[name]["dtype"], ix.t[name]["shape"])
                continue
            m = NORM_RE.search(name)
            if m and int(m.group(1)) in layers_with_experts:
                norms[int(m.group(1))] = decode_float(ix.read(name), ix.t[name]["dtype"], ix.t[name]["shape"]).reshape(-1)
                continue
        log(f"score: shard {si}/{len(shards)} {shard} done in {time.time() - t_shard:.1f}s")

    # ---- bias per block (exact names only)
    for L in layers_with_experts:
        for bname in BIAS_NAMES:
            cand = f"layers.{L}.ffn.{bname}"
            cands = [n for n in ix.t if re.search(rf"(?:^|\.)layers\.{L}\.(?:ffn|mlp)\.{re.escape(bname)}$", n)]
            if cands:
                biases[L] = decode_float(ix.read(cands[0]), ix.t[cands[0]]["dtype"], ix.t[cands[0]]["shape"]).reshape(-1)
                break
        else:
            biases[L] = np.zeros(n_expert, dtype=np.float32)

    # ---- routing mass per domain, then balanced average, per block
    block_rank = []
    domain_top = {}
    for L in layers_with_experts:
        if L not in gates:
            raise SystemExit(f"score: block {L} has experts but no router")
        G = gates[L]
        if G.shape[0] != n_expert:
            raise SystemExit(f"score: {gate_names[L]} has {G.shape[0]} rows, config declares {n_expert} experts")
        bias = biases[L]
        nw = norms.get(L)
        mass_per_dom = np.zeros((len(names), n_expert), dtype=np.float64)
        for c0 in range(0, tok_k.size, args.chunk):
            sl = slice(c0, min(c0 + args.chunk, tok_k.size))
            X = E_rows[inv[sl]]
            X = X / np.sqrt(np.mean(X * X, axis=1, keepdims=True) + eps)
            if nw is not None:
                X = X * nw[None, :]
            logits = X @ G.T
            act = activation(logits.astype(np.float64), scoring)
            boosted = act + bias[None, :]
            k = min(top_k, n_expert)
            idx = np.argpartition(-boosted, k - 1, axis=1)[:, :k]
            sel = np.take_along_axis(act, idx, axis=1)
            p = sel / np.maximum(sel.sum(axis=1, keepdims=True), 1e-30)
            d_c = dom_k[sl]
            for d in range(len(names)):
                rows = d_c == d
                if rows.any():
                    mass_per_dom[d] += np.bincount(idx[rows].ravel(), weights=p[rows].ravel(), minlength=n_expert)
        per_dom_norm = np.zeros_like(mass_per_dom)
        for d in range(len(names)):
            tot = mass_per_dom[d].sum()
            if tot > 0:
                per_dom_norm[d] = mass_per_dom[d] / tot
        present = np.array([mass_per_dom[d].sum() > 0 for d in range(len(names))])
        w = np.where(present, weights, 0.0)
        gate_mass = (w[:, None] * per_dom_norm).sum(axis=0) / max(w.sum(), 1e-30)

        energy = np.array([np.sqrt(max(sumsq[(L, e, "w1")] * sumsq[(L, e, "w3")] * sumsq[(L, e, "w2")], 0.0))
                           for e in range(n_expert)], dtype=np.float64)
        e_norm = energy / max(energy.max(), 1e-30)
        score = gate_mass * np.power(np.maximum(e_norm, 1e-12), args.energy_weight)
        order = np.argsort(-score, kind="stable").tolist()
        block_rank.append({"layer": L, "order": order, "scores": [float(s) for s in score],
                           "gate": [float(g) for g in gate_mass], "energy": [float(x) for x in energy]})
        domain_top[L] = {names[d]: [int(i) for i in np.argsort(-per_dom_norm[d])[:5]]
                         for d in range(len(names)) if present[d]}
        log(f"score: layer {L:>3}: ranked {n_expert} experts, top gate {[round(float(gate_mass[i]), 4) for i in order[:3]]}")

    # one ranking, one output per requested keep size (Recipe B 160 and Recipe A 192 of 384 = 5/12 and 1/2)
    targets = []
    for x in [v for v in args.keep.split(",") if v.strip()]:
        targets.append(int(x))
    for x in [v for v in args.keep_fraction.split(",") if v.strip()]:
        targets.append(parse_fraction(x, n_expert))
    targets = sorted(set(t if t > 0 else n_expert for t in targets)) or [n_expert]
    targets = [max(1, min(t, n_expert)) for t in targets]
    outputs = []
    for keep_n in targets:
        report = [{"layer": b["layer"], "keep": b["order"][:keep_n], "scores": b["scores"],
                   "gate": b["gate"], "energy": b["energy"]} for b in block_rank]
        path = args.out if len(targets) == 1 else (args.out[:-len(".vjscore")] if args.out.endswith(".vjscore") else args.out) + f".keep{keep_n}.vjscore"
        out = {"format": "vj-expert-score", "version": 1, "mode": "calibration", "n_expert": n_expert,
               "n_layer": len(report), "hidden": hidden, "top_k": top_k, "scoring_func": scoring,
               "domains": names, "layers": report}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        outputs.append({"path": path, "keep_per_block": keep_n, "keep_total": keep_n * len(report),
                        "keep_slots": len(report) * n_expert})
    kept = outputs[0]["keep_total"]
    meta = {
        "tool": "score_ds41_from_calib.py", "mode": "calibration (router-only proxy)",
        "proxy": "token embedding -> RMS norm -> layer ffn_norm (no attention/residual stream)",
        "model_dir_name": os.path.basename(os.path.normpath(args.model)),
        "tokens": int(tok_k.size), "dropped_oov": dropped, "oov_policy": args.oov,
        "unique_token_ids": int(uniq.size), "embedding_rows": int(rows_total),
        "vocab_coverage_pct": round(100.0 * uniq.size / rows_total, 3),
        "domains": {names[d]: {"weight": float(weights[d]), "tokens": int((dom_k == d).sum())} for d in range(len(names))},
        "blocks": len(block_rank), "experts_per_block": n_expert, "top_k": top_k, "scoring_func": scoring,
        "outputs": outputs,
        "per_block_domain_top5": {str(L): domain_top[L] for L in domain_top},
        "seconds": round(time.time() - t0, 1),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "args": {k: v for k, v in vars(args).items() if k != "model"},
    }
    meta_path = args.meta_out or (args.out + ".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    for o in outputs:
        print(f"score: calibration, {len(block_rank)} block(s), keep {o['keep_per_block']}/{n_expert} per block -> {o['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
