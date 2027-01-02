#!/usr/bin/env python3
"""Opus Step 1'.5 Real-Weight Quality Gate: per-role W4/Q2/Q3 hidden-state ablation.

Runs the UNMODIFIED $MNT/e/models-test/deepseek-v4.1-flash-1214/inference/model.py
graph on CPU PyTorch with the independent kernel_cpu.py stand-in, real 1214 shards
and real 5-domain calibration tokens.  Only module instances / weights are swapped;
model.py itself is never edited.

Usage (CPU only):
  nice -n 10 /srv/dev/opt/venvs/ds41-ref/bin/python run_real_w4_ablation.py \
      --layers 2,3 --tokens-per-domain 16 --out ablation_results.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

for _v in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_v] = ""

import numpy as np
import torch
from safetensors import safe_open

BASE = Path("$MNT/e/models-test/deepseek-v4.1-flash-1214")
INFERENCE = BASE / "inference"
KERNEL_CPU = Path("/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref/kernel_cpu.py")
CORPUS = Path("/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus")
WORK = Path(__file__).resolve().parent

FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


# ---------------------------------------------------------------------------
# unmodified model.py + independent CPU kernel, with unrelated import stubs
# ---------------------------------------------------------------------------
def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m


def load_reference():
    _stub("image_processor", IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3)
    _stub("engram", EngramLayout=type("EngramLayout", (), {}), NgramHashState=type("NgramHashState", (), {}))
    _stub("vision", Aligner=type("Aligner", (), {}), ViT=type("ViT", (), {}))
    spec = importlib.util.spec_from_file_location("kernel", KERNEL_CPU)
    kernel = importlib.util.module_from_spec(spec)
    sys.modules["kernel"] = kernel
    spec.loader.exec_module(kernel)
    sys.path.insert(0, str(INFERENCE))
    import model  # unmodified source file
    assert model.act_quant is kernel.act_quant
    assert model.fp4_gemm is kernel.fp4_gemm
    return model, kernel


# ---------------------------------------------------------------------------
# real shard access / real layer construction
# ---------------------------------------------------------------------------
class Shards:
    def __init__(self, root: Path):
        self.root = root
        self.wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.h = {}

    def get(self, name):
        shard = self.wm[name]
        if shard not in self.h:
            self.h[shard] = safe_open(str(self.root / shard), framework="pt", device="cpu")
        return self.h[shard].get_tensor(name)


class LazyExperts(torch.nn.Module):
    """Routed experts loaded only when the real router selects them (as in w17)."""

    def __init__(self, M, shards, layer, n, dim, inter, lim, scheme=None):
        super().__init__()
        self.M, self.sh, self.L, self.n = M, shards, layer, n
        self.dim, self.inter, self.lim = dim, inter, lim
        self.scheme = scheme  # None | recipeB | allQ3
        self.cache = {}
        self.used = set()

    def __getitem__(self, i):
        self.used.add(i)
        if i not in self.cache:
            if self.scheme is None:
                e = self.M.Expert(self.dim, self.inter, dtype=torch.float4_e2m1fn_x2, swiglu_limit=self.lim)
                for w in ("w1", "w2", "w3"):
                    lin = getattr(e, w)
                    lin.weight.data = self.sh.get(
                        f"layers.{self.L}.ffn.experts.{i}.{w}.weight"
                    ).view(torch.float4_e2m1fn_x2)
                    lin.scale.data = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.scale")
            else:
                e = self.M.Expert(self.dim, self.inter, dtype=torch.float32, swiglu_limit=self.lim)
                for w in ("w1", "w2", "w3"):
                    lin = getattr(e, w)
                    raw = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.weight")
                    sc = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.scale")
                    values = decode_fp4(raw, sc)
                    bits = 3 if (self.scheme == "recipeB" and w == "w2") else (2 if self.scheme == "recipeB" else 3)
                    setattr(e, w, VJSub4Linear(values, bits, group=64))
            self.cache[i] = e
        return self.cache[i]


def load_block(M, args, shards, layer_id):
    """Build a real Block with lazy routed experts, then load every non-routed tensor."""
    real_expert = M.Expert

    class Placeholder(torch.nn.Module):
        pass

    def factory(dim, inter, dtype=None, swiglu_limit=0.0):
        return Placeholder() if dtype == torch.float4_e2m1fn_x2 else real_expert(dim, inter, dtype, swiglu_limit)

    M.Expert = factory
    try:
        block = M.Block(layer_id, args)
    finally:
        M.Expert = real_expert

    sd = dict(block.named_parameters())
    state = {}
    for pname, p in sd.items():
        if ".experts." in pname and ".shared_experts." not in pname:
            continue
        key = f"layers.{layer_id}.{pname}"
        t = shards.get(key)
        if pname.endswith("wo_a.weight"):
            sc = shards.get(key.replace("weight", "scale"))
            ob, ib = t.shape[0] // sc.shape[0], t.shape[1] // sc.shape[1]
            t = (t.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float())
            t = t.flatten(2, 3).flatten(0, 1).bfloat16()
        elif t.dtype != p.dtype and p.dtype != torch.float4_e2m1fn_x2:
            t = t.to(p.dtype)  # e.g. compressor.wkv is stored bf16 but instantiated fp32
        state[pname] = t
    block.load_state_dict(state, strict=False)
    block.ffn.experts = LazyExperts(M, shards, layer_id, args.n_routed_experts,
                                    args.dim, args.moe_inter_dim, args.swiglu_limit)
    return block


# ---------------------------------------------------------------------------
# VJ quantizers (exact encoders from quant_repacker.cpp / VJQ_SUB4.md)
# ---------------------------------------------------------------------------
def fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).float()


def fast_round_scale(amax: torch.Tensor, inv: float) -> torch.Tensor:
    bits = amax.contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    e = exp - 127 + (man != 0).to(torch.int32)
    return ((e + 127) << 23).to(torch.int32).view(torch.float32)


def decode_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N,K] E4M3 with [N/32,K/32] E8M0 scales -> fp32 values."""
    n, k = weight.shape
    s = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)[:n, :k]
    return weight.float() * s


def decode_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N,K/2] packed E2M1 with [N,K/32] E8M0 scales -> fp32 values."""
    code = weight.view(torch.uint8)
    lo = FP4_TABLE[(code & 0x0F).long()]
    hi = FP4_TABLE[(code >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    return vals * scale.float().repeat_interleave(32, dim=1)


def decode_linear_weight(lin: torch.nn.Module) -> torch.Tensor:
    w = lin.weight
    if w.dtype == torch.float8_e4m3fn:
        return decode_fp8(w, lin.scale)
    if w.dtype == torch.float4_e2m1fn_x2:
        return decode_fp4(w, lin.scale)
    return w.detach().float()


def pack_q4(w: torch.Tensor):
    """VJ_Q4_DOT8: row blocks of 32, fp16(amax/7), signed i4 in [-7,7]."""
    n, k = w.shape
    assert k % 32 == 0
    x = w.float().reshape(n, k // 32, 32)
    amax = x.abs().amax(-1, keepdim=True)
    d = fp16(amax / 7.0)
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    codes = torch.round(x * inv).clamp(-7, 7).to(torch.int8).reshape(n, k)
    return codes, d.squeeze(-1).to(torch.float16).contiguous()


def act_q4(x: torch.Tensor):
    """dot8 activation plane: per-32 peak/7 fp32 scale, i4 codes clamped [-8,7]."""
    m, k = x.shape
    z = x.float().reshape(m, k // 32, 32)
    amax = z.abs().amax(-1, keepdim=True)
    s = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    v = z / s
    q = torch.where(v >= 0, torch.floor(v + 0.5), torch.ceil(v - 0.5))
    return q.clamp(-8, 7).to(torch.int8), s.squeeze(-1).contiguous()


def q4_gemm_core(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = act_q4(x)
    acc = torch.zeros(m, n, dtype=torch.float32)
    for b in range(nb):
        d = ac[:, b, :].float() @ codes[:, b * 32:(b + 1) * 32].float().T
        acc += d * asc[:, b, None] * scales[:, b].float()[None, :]
    return acc.to(torch.bfloat16)


class VJQ4Linear(torch.nn.Module):
    def __init__(self, codes, scales):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.in_features = codes.shape[1]
        self.out_features = codes.shape[0]

    @classmethod
    def from_linear(cls, lin):
        c, s = pack_q4(decode_linear_weight(lin))
        return cls(c, s)

    def forward(self, x):
        return q4_gemm_core(x.reshape(-1, self.in_features), self.codes, self.scales).view(*x.shape[:-1], self.out_features)


def pack_sub4(w: torch.Tensor, bits: int, group: int = 64):
    """VJ_Q2/Q3_DOT8 affine encoder, fp16 scale/zero, group 64."""
    n, k = w.shape
    assert bits in (2, 3) and k % group == 0
    top = (1 << bits) - 1
    g = w.float().reshape(n, k // group, group)
    lo = g.amin(-1, keepdim=True)
    hi = g.amax(-1, keepdim=True)
    d = torch.where(hi == lo, torch.ones_like(lo), (hi - lo) / float(top))
    dh = fp16(d)
    d = torch.where(dh == 0, torch.ones_like(dh), dh)
    z = fp16(-lo / d)
    v = (g / d + z).clamp(0, float(top))
    codes = torch.round(v).to(torch.uint8)  # ties-to-even, matching the C++ encoder
    return codes.reshape(n, k).contiguous(), dh.squeeze(-1).to(torch.float16), z.squeeze(-1).to(torch.float16)


def sub4_gemm_core(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                   bits: int, group: int = 64) -> torch.Tensor:
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = act_q4(x)
    assert group == 64 and nb % 2 == 0
    acc = torch.zeros(m, n, dtype=torch.float32)
    for b in range(nb):
        dot = ac[:, b, :].float() @ codes[:, b * 32:(b + 1) * 32].float().T
        sx = ac[:, b, :].sum(-1).float()
        gi = b // 2
        s = scale[:, gi].float()[None, :]
        z = zero[:, gi].float()[None, :]
        acc += s * asc[:, b, None] * (dot - z * sx[:, None])
    return acc.to(torch.bfloat16)


class VJSub4Linear(torch.nn.Module):
    def __init__(self, values, bits, group=64):
        super().__init__()
        c, s, z = pack_sub4(values, bits, group)
        self.register_buffer("codes", c)
        self.register_buffer("scale", s)
        self.register_buffer("zero", z)
        self.bits, self.group = bits, group
        self.in_features, self.out_features = c.shape[1], c.shape[0]

    def forward(self, x):
        return sub4_gemm_core(x.reshape(-1, self.in_features), self.codes, self.scale, self.zero,
                              self.bits, self.group).view(*x.shape[:-1], self.out_features)


def requant_fp8_block(w: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 weight -> verbatim FP8 E4M3 with E8M0 32x32 block scales, back to bf16."""
    n, k = w.shape
    x = w.float().reshape(n // 32, 32, k // 32, 32).permute(0, 2, 1, 3).contiguous()
    amax = x.abs().amax((-1, -2), keepdim=True).clamp(min=1e-4)
    s = fast_round_scale(amax, 1.0 / 448.0)
    q = (x / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).permute(0, 2, 1, 3).reshape(n, k).bfloat16()


class WoAQ4:
    """W4A4 dot8 replacement for the block-diagonal wo_a einsum in model.Attention."""

    def __init__(self, native_bf16_weight: torch.Tensor, groups: int):
        # model.Attention views this as [groups, o_lora_rank, head_dim_per_group].
        rows_per_group = native_bf16_weight.shape[0] // groups
        w = native_bf16_weight.float().reshape(groups, rows_per_group, -1)
        codes = []
        scales = []
        for g in range(groups):
            c, s = pack_q4(w[g])
            codes.append(c)
            scales.append(s)
        self.codes = codes
        self.scales = scales
        self.groups = groups
        self.out_features = rows_per_group

    def __call__(self, o: torch.Tensor) -> torch.Tensor:
        b, s, g, d = o.shape
        outs = [
            q4_gemm_core(o[:, :, gi, :].reshape(b * s, d), self.codes[gi], self.scales[gi]).view(b, s, self.out_features)
            for gi in range(g)
        ]
        return torch.stack(outs, dim=2).to(o.dtype)


# ---------------------------------------------------------------------------
# runtime patching helpers (model.py source is untouched)
# ---------------------------------------------------------------------------
_EINSUM_ORIG = torch.einsum
_WOA_ACTIVE = {"fn": None}


def _patched_einsum(equation, *operands, **kwargs):
    if _WOA_ACTIVE["fn"] is not None and equation == "bsgd,grd->bsgr" and len(operands) == 2:
        return _WOA_ACTIVE["fn"](operands[0])
    return _EINSUM_ORIG(equation, *operands, **kwargs)


torch.einsum = _patched_einsum


@dataclass
class Variant:
    name: str
    roles: tuple = ()
    woa: str | None = None  # "q4"; native FP8 is the untouched baseline
    experts: str | None = None  # recipeB | allQ3


TRUNK_ROLES = ("attn.wq_b", "attn.wo_b", "ffn.shared_experts.w1",
               "ffn.shared_experts.w2", "ffn.shared_experts.w3")
VARIANTS = [
    Variant("wq_b_q4", ("attn.wq_b",)),
    Variant("wo_b_q4", ("attn.wo_b",)),
    Variant("wo_a_q4", (), "q4"),
    Variant("wo_a_fp8"),  # verbatim native FP8 = the baseline itself
    Variant("wq_a_q4", ("attn.wq_a",)),
    Variant("wkv_q4", ("attn.wkv",)),
    Variant("compressor_wkv_q4", ("attn.compressor.wkv",)),
    Variant("shared_experts_q4", TRUNK_ROLES[2:]),
    Variant("experts_fp4_native"),
    Variant("experts_recipeB", (), None, "recipeB"),
    Variant("experts_allQ3", (), None, "allQ3"),
    Variant("trunk_q4+recipeB", TRUNK_ROLES, None, "recipeB"),
    Variant("trunk_q4+allQ3", TRUNK_ROLES, None, "allQ3"),
]


def get_role(block, path):
    obj = block
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def set_role(block, path, value):
    parts = path.split(".")
    obj = block
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def apply_variant(block, variant):
    undo = []
    woa_fn = None
    for path in variant.roles:
        old = get_role(block, path)
        set_role(block, path, VJQ4Linear.from_linear(old))
        undo.append(("role", path, old))
    if variant.woa == "q4":
        woa_fn = WoAQ4(block.attn.wo_a.weight, block.attn.n_local_groups)
    elif variant.woa == "fp8":
        old = block.attn.wo_a.weight.data.clone()
        block.attn.wo_a.weight.data = requant_fp8_block(old.float())
        undo.append(("woa_weight", None, old))
    if variant.experts is not None:
        old = block.ffn.experts
        new = LazyExperts(old.M, old.sh, old.L, old.n, old.dim, old.inter, old.lim, variant.experts)
        block.ffn.experts = new
        undo.append(("experts", None, old))
    return undo, woa_fn


def restore_variant(block, undo):
    for kind, key, old in reversed(undo):
        if kind == "role":
            set_role(block, key, old)
        elif kind == "woa_weight":
            block.attn.wo_a.weight.data = old
        elif kind == "experts":
            block.ffn.experts = old


def forward_block(block, x, M, reset_shared=True, woa_fn=None):
    if reset_shared:
        M.shared_attn = M.SharedAttentionRuntime()
    pre = M.make_identity_pre_mix(x, M_hc_mult(x))
    _WOA_ACTIVE["fn"] = woa_fn
    try:
        with torch.inference_mode():
            out, _ = block(x, 0, pre, None)
    finally:
        _WOA_ACTIVE["fn"] = None
    return out.float().clone()


def M_hc_mult(x):
    return x.shape[2]


def metrics(ref: torch.Tensor, out: torch.Tensor):
    a = ref.detach().numpy().astype(np.float64).ravel()
    b = out.detach().numpy().astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "cosine": float(np.dot(a, b) / (na * nb)),
        "relL2": float(np.linalg.norm(a - b) / na),
    }


def sample_tokens(n_per_domain: int):
    toks = np.load(CORPUS / "calib_tokens.npy", mmap_mode="r")
    dom = np.load(CORPUS / "calib_domains.npy", mmap_mode="r")
    picks = []
    for d in range(5):
        idx = np.flatnonzero(np.asarray(dom) == d)
        sel = np.linspace(0, len(idx) - 1, n_per_domain).round().astype(int)
        picks.extend(idx[sel].tolist())
    picks = sorted(picks)
    ids = np.asarray([int(toks[i]) for i in picks], dtype=np.int64)
    return ids, np.asarray(dom)[picks]


def build_input(M, shards, ids, args):
    emb = shards.get("embed.weight")[ids].contiguous()
    return emb.unsqueeze(0).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)


def selftest(M, shards):
    """Weight-level sanity against w16: Q4 ~= 0.098, Q2 ~= 0.464, Q3 ~= 0.200."""
    lin = M.Linear(5120, 1280)
    lin.weight.data = shards.get("layers.2.attn.wq_a.weight")
    lin.scale.data = shards.get("layers.2.attn.wq_a.scale")
    ref = decode_linear_weight(lin)
    deq = pack_q4(ref)
    codes, scales = deq
    got = codes.float() * scales.float().repeat_interleave(32, 1)
    q4 = metrics(ref, got)
    raw = shards.get("layers.2.ffn.experts.0.w1.weight")
    sc = shards.get("layers.2.ffn.experts.0.w1.scale")
    eref = decode_fp4(raw, sc)
    out = {}
    for bits in (2, 3):
        c, s, z = pack_sub4(eref, bits, 64)
        deq = (c.float() - z.float().repeat_interleave(64, 1)) * s.float().repeat_interleave(64, 1)
        out[f"q{bits}"] = metrics(eref, deq)
    return {"q4_trunk_weight": q4, "expert_w1": out}


def run_layer(M, args, shards, layer_id, x, results, log, reset_shared=True):
    log(f"=== real layer {layer_id}: building block ===")
    block = load_block(M, args, shards, layer_id)
    baseline = forward_block(block, x, M, reset_shared=reset_shared)
    log(f"layer {layer_id} baseline norm {baseline.float().norm().item():.4f} "
        f"experts_used={len(block.ffn.experts.used)}")
    results[str(layer_id)] = {}
    for v in VARIANTS:
        if v.name in ("experts_fp4_native", "wo_a_fp8"):
            results[str(layer_id)][v.name] = {"cosine": 1.0, "relL2": 0.0, "native_control": True}
            log(f"  {v.name:24s} cosine=1.000000 relL2=0.000000 (native control)")
            continue
        t0 = time.monotonic()
        undo, woa_fn = apply_variant(block, v)
        try:
            out = forward_block(block, x, M, reset_shared=reset_shared, woa_fn=woa_fn)
        finally:
            restore_variant(block, undo)
        m = metrics(baseline, out)
        results[str(layer_id)][v.name] = m
        log(f"  {v.name:24s} cosine={m['cosine']:.6f} relL2={m['relL2']:.6f} "
            f"({time.monotonic() - t0:.1f}s)")
    return block, baseline


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2,3")
    ap.add_argument("--tokens-per-domain", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=str(WORK / "ablation_results.json"))
    return ap.parse_args()


def main():
    a = parse_args()
    torch.set_num_threads(a.threads)
    M, _kernel = load_reference()
    torch.set_default_dtype(torch.bfloat16)
    M.world_size = 1
    M.rank = 0
    M.default_dtype = torch.float8_e4m3fn
    cfg = json.loads((INFERENCE / "config.json").read_text())
    args = M.ModelArgs(**cfg)
    args.max_seq_len = max(128, a.tokens_per_domain * 5)
    shards = Shards(BASE)

    t0 = time.monotonic()

    def log(msg):
        print(f"[{time.monotonic() - t0:8.1f}s] {msg}", flush=True)

    ids, dom = sample_tokens(a.tokens_per_domain)
    log(f"tokens={len(ids)} domains={np.bincount(dom, minlength=5).tolist()} "
        f"ids[:8]={ids[:8].tolist()}")
    x = build_input(M, shards, ids, args)
    results = {
        "meta": {
            "work": str(WORK), "model_py": str(INFERENCE / "model.py"),
            "kernel_cpu": str(KERNEL_CPU), "checkpoint": str(BASE),
            "tokens_file": str(CORPUS / "calib_tokens.npy"),
            "token_count": int(len(ids)), "tokens_per_domain": a.tokens_per_domain,
            "domain_counts": np.bincount(dom, minlength=5).tolist(),
            "layers": [int(v) for v in a.layers.split(",")],
            "metric": "cosine and relL2 over the full flattened block-output hidden state",
            "q4": "signed i4 W4A4 dot8, fp16(amax/7) per 32 weights, i4 activations peak/7",
            "sub4": "affine Q2/Q3 fp16(scale,zero), group 64, i4 activations, integer dot + affine epilogue",
        },
        "selftest": selftest(M, shards),
    }
    log("selftest " + json.dumps(results["selftest"]))

    layer_ids = [int(v) for v in a.layers.split(",")]
    keep_layer2 = None
    for lid in layer_ids:
        # A non-source layer reads the source layer's shared KV/index. Replay a native
        # layer 2 first, then keep that shared_attn state fixed for *every* layer-3 run.
        if lid == 3 and keep_layer2 is not None:
            M.shared_attn = M.SharedAttentionRuntime()
            with torch.inference_mode():
                keep_layer2(x, 0, M.make_identity_pre_mix(x, args.hc_mult), None)
            log("seeded layer 3 with native layer 2 shared KV/index state")
        block, ref = run_layer(M, args, shards, lid, x, results, log, reset_shared=(lid != 3))
        if lid == 2:
            keep_layer2 = block
        json.dump(results, open(a.out, "w"), indent=2)

    json.dump(results, open(a.out, "w"), indent=2)
    log("wrote " + a.out)


if __name__ == "__main__":
    main()
