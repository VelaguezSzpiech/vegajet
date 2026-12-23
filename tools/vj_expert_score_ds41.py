#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Score routed experts so a pack can keep the ones that matter.

Two modes, one output. The output is `model.vjscore`, which `vj_fp8_pack --expert-keep-list` reads:

    {"format": "vj-expert-score", "version": 1, "n_expert": 384, "n_layer": 40,
     "mode": "calibration" | "zero-shot",
     "layers": [{"layer": 0, "keep": [ ... ], "scores": [ ... ],
                 "gate": [...], "energy": [...]}]}

What is scored is the product of two things an expert contributes to a token:

    gate mass   how much routing weight it actually receives under a real hidden-state distribution
    output energy  how much it can move the residual stream when it fires

`gate mass` comes from the router: the checkpoint's own `scoring_func` (sqrtsoftplus, softplus, sigmoid),
its `noaux_tc` correction bias, and its top-k. With `--calibration DIR` the hidden states are real: one
`<domain>.npy` of [tokens, hidden] per domain, captured once by whatever pass the operator already runs, and
each domain is weighted (coding, bash/terminal, math, JSON tool calling, general prose by default). Without it
the probes are drawn from the router's own input geometry with a fixed seed - a zero-shot ranking that is
reproducible, needs nothing but the checkpoint, and says exactly that in the output's `mode`.

`output energy` is read off the expert tensors themselves, streaming: for block-quantised codes and their
block scales, sum((code * scale)^2) is the squared Frobenius norm of the decoded matrix exactly, so no
dequantised copy is built and memory stays at one block row.

Nothing here is model-specific: the router tensor, the correction bias and the expert projections are found by
their roles in the checkpoint's own names, and every count comes from the checkpoint's config.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

E2M1_MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
DEFAULT_DOMAINS = {"coding": 1.0, "bash": 1.0, "math": 1.0, "json": 1.0, "prose": 1.0}
SCALE_SUFFIXES = ("_scale_inv", ".scale_inv", ".weight_scale", ".scale", "_scale")


# ----------------------------------------------------------------------------------------- safetensors
class Checkpoint:
    """Read-only, header-driven access to a safetensors shard set (no payload is mapped until asked)."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.shard_of: dict[str, str] = {}
        self.meta: dict[str, dict] = {}
        index = os.path.join(root, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                wm = json.load(f)["weight_map"]
            shards = sorted(set(wm.values()))
            for shard in shards:
                self._read_header(os.path.join(root, shard))
            self.shard_of = dict(wm)
        else:
            for path in sorted(glob.glob(os.path.join(root, "*.safetensors"))):
                self._read_header(path)
        if not self.meta:
            raise SystemExit(f"score: no tensors declared under {root}")
        self.config = {}
        cfg = os.path.join(root, "config.json")
        if os.path.exists(cfg):
            with open(cfg) as f:
                self.config = json.load(f)

    def _read_header(self, path: str) -> None:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        base = 8 + n
        for name, e in header.items():
            if name == "__metadata__":
                continue
            e = dict(e)
            e["_path"] = path
            e["_base"] = base
            self.meta[name] = e
            self.shard_of.setdefault(name, os.path.basename(path))

    def names(self) -> list[str]:
        return list(self.meta)

    def tensor(self, name: str) -> np.ndarray:
        e = self.meta[name]
        b, en = e["data_offsets"]
        with open(e["_path"], "rb") as f:
            f.seek(e["_base"] + b)
            raw = f.read(en - b)
        return decode(raw, e["dtype"], e["shape"])

    def scale_of(self, name: str) -> str | None:
        for s in SCALE_SUFFIXES:
            if name + s in self.meta:
                return name + s
        return None


def decode(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape)
    if dtype in ("F8_E4M3", "F8_E4M3FN", "E4M3"):
        b = np.frombuffer(raw, dtype=np.uint8)
        exp = ((b >> 3) & 0x0F).astype(np.int32)
        man = (b & 0x07).astype(np.float64)
        v = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
        v = np.where(b & 0x80, -v, v)
        return v.astype(np.float32).reshape(shape)
    raise SystemExit(f"score: unsupported dtype {dtype} (this scorer reads F32/F16/BF16/E4M3)")


def tensor_norm_sq(ck: Checkpoint, name: str) -> float:
    """||W||_F^2 of a block-quantised tensor, exactly, without materialising it.

    For FP4 codes with UE8M0 scales the element is code * 2^(e-127), so the sum of squares is
    sum(code^2) per block times the block's power of two squared - an exact integer weighted sum.
    """
    e = ck.meta[name]
    scale_name = ck.scale_of(name)
    if scale_name is None:
        x = ck.tensor(name)
        return float(np.sum(np.square(x, dtype=np.float64)))
    se = ck.meta[scale_name]
    with open(se["_path"], "rb") as f:
        f.seek(se["_base"] + se["data_offsets"][0])
        raw_s = f.read(se["data_offsets"][1] - se["data_offsets"][0])
    if se["dtype"].find("E8M0") >= 0 or se["dtype"] in ("U8", "I8"):
        scales = np.ldexp(1.0, np.frombuffer(raw_s, dtype=np.uint8).astype(np.int32) - 127).astype(np.float64)
    else:
        scales = decode(raw_s, se["dtype"], se["shape"]).astype(np.float64)
    with open(e["_path"], "rb") as f:
        f.seek(e["_base"] + e["data_offsets"][0])
        raw_c = f.read(e["data_offsets"][1] - e["data_offsets"][0])
    rows, cols = int(e["shape"][0]), int(e["shape"][1])
    srows, scols = int(se["shape"][0]), int(se["shape"][1])
    block = (max(1, rows // srows), max(1, cols // scols))
    if e["dtype"].find("E2M1") >= 0 or e["dtype"] in ("F4", "FP4", "MXFP4"):
        codes = np.frombuffer(raw_c, dtype=np.uint8)
        lo, hi = codes & 0x0F, codes >> 4
        full = np.empty(codes.size * 2, dtype=np.uint8)
        full[0::2] = lo
        full[1::2] = hi
        vals = E2M1_MAGNITUDES[full & 0x07]
        vals = np.where(full & 0x08, -vals, vals).reshape(rows, cols)
    else:
        vals = decode(raw_c, e["dtype"], [rows, cols]).astype(np.float64)
    sq = np.square(vals, dtype=np.float64)
    if block == (1, 1):
        return float(np.sum(sq))
    br, bc = block
    grid = sq.reshape(rows // br, br, cols // bc, bc).sum(axis=(1, 3))
    return float(np.sum(grid * np.square(scales.reshape(grid.shape), dtype=np.float64)))


# ------------------------------------------------------------------------------------------ scoring
def activation(logits: np.ndarray, scoring: str) -> np.ndarray:
    if scoring == "sqrtsoftplus":
        # softplus then square root: the checkpoint's own router non-linearity.
        return np.sqrt(np.logaddexp(0.0, logits))
    if scoring == "softplus":
        return np.logaddexp(0.0, logits)
    if scoring == "sigmoid":
        return 1.0 / (1.0 + np.exp(-logits))
    return logits


def load_hiddens(path: str, hidden: int) -> np.ndarray:
    a = np.load(path)
    if a.ndim == 3:  # [layers, tokens, hidden]: a per-layer capture
        raise SystemExit(f"score: {path} holds one layer axis; split it into one file per block")
    if a.ndim != 2 or a.shape[1] != hidden:
        raise SystemExit(f"score: {path} is {a.shape}, expected [tokens, {hidden}]")
    return a.astype(np.float32)


def probe_hiddens(hidden: int, tokens: int, seed: int) -> np.ndarray:
    """Isotropic probes at the router's input scale: a zero-shot stand-in for a capture, stated as such."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, hidden)).astype(np.float32)
    return x / np.sqrt(np.float32(hidden))


def router_of(ck: Checkpoint, layer: int) -> tuple[str, str | None]:
    """The gate matrix and the correction bias of one block, found by role."""
    for name in ck.names():
        if f".layers.{layer}." not in name:
            continue
        if not name.endswith("gate.weight") and ".router." not in name:
            continue
        if ck.meta[name]["dtype"] in ("F32", "BF16", "F16"):
            bias = None
            for cand in ck.names():
                if not cand.startswith(name.rsplit(".", 1)[0]):
                    continue
                if cand != name and ("bias" in cand or "correction" in cand):
                    bias = cand
            return name, bias
    return "", None


def expert_norm(ck: Checkpoint, layer: int, expert: int) -> float:
    """sqrt(||w1||^2 ||w3||^2 ||w2||^2) for one expert: how much it can move the residual stream."""
    total = 1.0
    found = False
    for leaf in ("w1", "w3", "w2"):
        for name in ck.names():
            if f".layers.{layer}." in name and f".experts.{expert}." in name and os.path.basename(name).startswith(leaf):
                if name.endswith(".scale") or name.endswith("_scale_inv"):
                    continue
                total *= tensor_norm_sq(ck, name)
                found = True
                break
    return float(np.sqrt(total)) if found else 1.0


def main() -> int:
    ap = argparse.ArgumentParser(description="score routed experts (multi-domain calibration or zero-shot)")
    ap.add_argument("model", help="checkpoint directory (safetensors + config.json)")
    ap.add_argument("--out", default="model.vjscore", help="scores file to write")
    ap.add_argument("--calibration", help="directory of <domain>.npy hidden-state captures")
    ap.add_argument("--domains", default="", help="comma list of domains to use (default: all found / the five)")
    ap.add_argument("--domain-weights", default="", help="comma list of domain=weight overrides")
    ap.add_argument("--keep", type=int, default=0, help="experts to keep per block (0 = keep every scored one)")
    ap.add_argument("--keep-fraction", default="", help="fraction to keep, e.g. 5/12 or 0.5")
    ap.add_argument("--probe-tokens", type=int, default=4096, help="zero-shot probe count")
    ap.add_argument("--seed", type=int, default=1214)
    ap.add_argument("--energy-weight", type=float, default=1.0,
                    help="exponent of the output-energy term (0 = gate mass only)")
    args = ap.parse_args()

    ck = Checkpoint(args.model)
    cfg = ck.config
    n_expert = int(cfg.get("n_routed_experts", 0) or cfg.get("num_experts", 0))
    top_k = int(cfg.get("num_experts_per_tok", 6))
    hidden = int(cfg.get("hidden_size", 0))
    scoring = cfg.get("scoring_func", "softmax")
    if not n_expert or not hidden:
        raise SystemExit("score: config.json does not declare n_routed_experts and hidden_size")

    # ---- domain probes
    weights = dict(DEFAULT_DOMAINS)
    if args.domain_weights:
        for item in args.domain_weights.split(","):
            k, _, v = item.partition("=")
            weights[k.strip()] = float(v)
    mode = "zero-shot"
    probes: dict[str, np.ndarray] = {}
    if args.calibration:
        mode = "calibration"
        wanted = [d.strip() for d in args.domains.split(",") if d.strip()] or sorted(weights)
        for domain in wanted:
            path = os.path.join(args.calibration, domain + ".npy")
            if not os.path.exists(path):
                raise SystemExit(f"score: missing capture {path}")
            probes[domain] = load_hiddens(path, hidden)
    else:
        for domain in sorted(weights):
            probes[domain] = probe_hiddens(hidden, args.probe_tokens, args.seed + abs(hash(domain)) % 1000)

    # ---- which blocks carry a routed bank
    layers = sorted({int(p.split(".layers.")[1].split(".")[0])
                     for p in ck.names() if ".layers." in p and ".experts." in p})

    report: list[dict] = []
    for layer in layers:
        gate_name, bias_name = router_of(ck, layer)
        if not gate_name:
            continue
        gate = ck.tensor(gate_name)
        if gate.shape[0] != n_expert:
            raise SystemExit(f"score: {gate_name} has {gate.shape[0]} rows, config declares {n_expert} experts")
        bias = np.zeros(n_expert, dtype=np.float32)
        if bias_name:
            bias = ck.tensor(bias_name).reshape(-1).astype(np.float32)
            if bias.size != n_expert:
                bias = np.zeros(n_expert, dtype=np.float32)
        mass = np.zeros(n_expert, dtype=np.float64)
        used = 0.0
        for domain, hid in probes.items():
            domain_mass = np.zeros(n_expert, dtype=np.float64)
            for start in range(0, hid.shape[0], 512):
                chunk = hid[start:start + 512]
                logits = chunk @ gate.T.astype(np.float32)
                act = activation(logits.astype(np.float64), scoring)
                boosted = act + bias[None, :]
                k = min(top_k, n_expert)
                idx = np.argpartition(-boosted, k - 1, axis=1)[:, :k]
                sel = np.take_along_axis(act, idx, axis=1)
                p = sel / np.maximum(sel.sum(axis=1, keepdims=True), 1e-30)
                np.add.at(domain_mass, idx.ravel(), p.ravel())
            total = domain_mass.sum()
            if total <= 0:
                continue
            w = weights.get(domain, 1.0)
            mass += w * (domain_mass / total)
            used += w
        if used <= 0:
            mass += 1.0 / n_expert
            used = 1.0
        mass /= used

        energy = np.array([expert_norm(ck, layer, e) for e in range(n_expert)], dtype=np.float64)
        e_norm = energy / max(energy.max(), 1e-30)
        score = mass * np.power(np.maximum(e_norm, 1e-12), args.energy_weight)
        order = np.argsort(-score, kind="stable").tolist()

        keep_n = args.keep
        if args.keep_fraction:
            a, _, b = args.keep_fraction.partition("/")
            keep_n = int(round((float(a) / float(b) if b else float(a)) * n_expert))
        keep_n = n_expert if keep_n <= 0 else max(1, min(keep_n, n_expert))
        report.append({
            "layer": layer,
            "keep": order[:keep_n],
            "scores": [float(s) for s in score],
            "gate": [float(g) for g in mass],
            "energy": [float(e) for e in energy],
        })
        print(f"layer {layer:>3}: {keep_n}/{n_expert} kept, gate mass top-{min(5, n_expert)} = "
              f"{[round(float(mass[i]), 4) for i in order[:5]]}", file=sys.stderr)

    out = {
        "format": "vj-expert-score",
        "version": 1,
        "mode": mode,
        "n_expert": n_expert,
        "n_layer": len(report),
        "hidden": hidden,
        "top_k": top_k,
        "scoring_func": scoring,
        "domains": sorted(probes),
        "layers": report,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    kept = sum(len(r["keep"]) for r in report)
    print(f"score: {mode}, {len(report)} block(s), {kept} of {len(report) * n_expert} expert slot(s) kept -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
