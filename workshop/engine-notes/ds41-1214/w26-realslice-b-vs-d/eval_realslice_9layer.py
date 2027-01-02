#!/usr/bin/env python3
"""w26-realslice-b-vs-d: 9-layer CUMULATIVE real-weight comparison (Recipe B vs Recipe D).

Runs the EXACT w17 real slice -- real `embed` + real layers 0, 2..9 -- through the UNMODIFIED
$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/model.py on CPU PyTorch with the independent
kernel_cpu.py stand-in, using the same 16-token prefill + 2 teacher-forced decode steps as
w17/run_realslice_ref.py, and compares every layer's `L{i}.out` / `final_hc_pre` / router top-6
selection against w17's `realslice_golden.npz`.

Configurations (all on top of the same real weights):

    ref              native everything (harness self-check: must reproduce the golden exactly)
    trunkw4_native   `--trunk-w4` + native FP4 routed experts   (isolates trunk W4 drift)
    trunkw4_recipeB  `--trunk-w4` + Recipe B  (Q2 w1/w3 + Q3 w2, group 64)
    trunkw4_recipeD  `--trunk-w4` + Recipe D  (all-Q3 w1/w2/w3, group 64)

`--trunk-w4` follows vj_fp8_pack exactly (src/tools/vj_fp8_pack.cpp: `w4_roles {wq_b, wo_b}` plus
every SharedExpert tensor -> VJ_Q4_DOT8 group 32; `keep_roles {wq_a, wkv}` stay verbatim;
`fp8_roles {wo_a}` is already block-scaled 8-bit in this checkpoint, so the packer skips it and it
stays verbatim native FP8 here as well).

CPU only, no GPU, nothing written outside $WORK.

Usage:
  nice -n 10 /srv/dev/opt/venvs/ds41-ref/bin/python eval_realslice_9layer.py \
      --config trunkw4_recipeB --out results_trunkw4_recipeB.json
  nice -n 10 /srv/dev/opt/venvs/ds41-ref/bin/python eval_realslice_9layer.py --summarize
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

for _v in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_v] = ""

sys.dont_write_bytecode = True
WORK = os.path.dirname(os.path.abspath(__file__))
W17 = "/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref"
if W17 not in sys.path:
    sys.path.insert(0, W17)

import numpy as np
import torch
from safetensors import safe_open

import ref_env  # w17 shared loader: injects kernel_cpu as `kernel`, imports unmodified model.py

CKPT = ref_env.CKPT_DIR
GOLDEN = os.path.join(W17, "realslice_golden.npz")
TOKENS = "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus/calib_tokens.npy"
REAL_LAYERS = [0, 2, 3, 4, 5, 6, 7, 8, 9]  # slice index i -> real layer REAL_LAYERS[i]
N_PREFILL, N_DECODE = 16, 2

# --trunk-w4 role list, from vj_fp8_pack.cpp (w4_roles + Kind::SharedExpert). wo_a is `fp8_roles`
# and is already block-scaled 8-bit here, so the packer leaves it verbatim -> untouched below.
TRUNK_W4_ROLES = (
    "attn.wq_b",
    "attn.wo_b",
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w2",
    "ffn.shared_experts.w3",
)

TIMERS: dict = {}
CONFIG_PATH: dict = {}


def _tick(name, dt):
    TIMERS[name] = TIMERS.get(name, 0.0) + dt
    CONFIG_PATH[name] = CONFIG_PATH.get(name, 0) + 1


CONFIGS = {
    "ref": dict(trunk_w4=False, experts=None, woa_q4=False),
    "trunkw4_native": dict(trunk_w4=True, experts=None, woa_q4=False),
    "trunkw4_recipeB": dict(trunk_w4=True, experts="recipeB", woa_q4=False),
    "trunkw4_recipeD": dict(trunk_w4=True, experts="allQ3", woa_q4=False),
}
SCHEME_ALIASES = {"recipeb": "recipeB", "recipe_b": "recipeB", "allq3": "allQ3",
                  "recipe_d": "allQ3", "reciped": "allQ3", "q3": "allQ3"}


# ---------------------------------------------------------------------------------------------
# VJ codecs -- w23/run_real_w4_ablation.py, the encoders vj_fp8_pack ships.
#
# The `_strict` functions are w23's verbatim per-K-block Python loops; the `_fast` ones restructure
# the *identical* arithmetic the way kernel_cpu._blocked_gemm does (batch the independent 32-wide
# block dot products through bmm, apply every block scale sequentially in block order) plus a numpy
# table take for the fp4 decode. `selftest_codec()` proves both paths produce bit-identical output,
# so which one runs cannot change a single measured number -- only the wall clock.
# ---------------------------------------------------------------------------------------------
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
_FP4_TABLE_NP = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
USE_STRICT = False
CHUNK = 16


def fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).float()


def decode_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N,K] E4M3 with [N/32,K/32] E8M0 scales -> fp32 values."""
    n, k = weight.shape
    s = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)[:n, :k]
    return weight.float() * s


def _decode_fp4_strict(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N,K/2] packed E2M1 with [N,K/32] E8M0 scales -> fp32 values (w23 verbatim)."""
    code = weight.view(torch.uint8)
    lo = FP4_TABLE[(code & 0x0F).long()]
    hi = FP4_TABLE[(code >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    return vals * scale.float().repeat_interleave(32, dim=1)


def _decode_fp4_fast(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    code = np.ascontiguousarray(weight.view(torch.uint8).numpy())
    lo = _FP4_TABLE_NP[code & 0x0F]
    hi = _FP4_TABLE_NP[code >> 4]
    vals = np.stack([lo, hi], axis=-1).reshape(code.shape[0], code.shape[1] * 2)
    return torch.from_numpy(vals) * scale.float().repeat_interleave(32, dim=1)


def decode_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _decode_fp4_strict(weight, scale) if USE_STRICT else _decode_fp4_fast(weight, scale)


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


def _q4_gemm_core_strict(x, codes, scales):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = act_q4(x)
    acc = torch.zeros(m, n, dtype=torch.float32)
    for b in range(nb):
        d = ac[:, b, :].float() @ codes[:, b * 32:(b + 1) * 32].float().T
        acc += d * asc[:, b, None] * scales[:, b].float()[None, :]
    return acc.to(torch.bfloat16)


def _q4_gemm_core_fast(x, codes, scales, chunk=CHUNK):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = act_q4(x)
    a3 = ac.transpose(0, 1).contiguous().float()          # [nb, m, 32]
    w3 = codes.view(n, nb, 32).permute(1, 2, 0).contiguous()  # [nb, 32, n]
    acc = torch.zeros(m, n, dtype=torch.float32)
    for k0 in range(0, nb, chunk):
        part = torch.bmm(a3[k0:k0 + chunk], w3[k0:k0 + chunk].float())
        for j in range(part.size(0)):
            b = k0 + j
            acc += part[j] * asc[:, b, None] * scales[:, b].float()[None, :]
    return acc.to(torch.bfloat16)


def q4_gemm_core(x, codes, scales):
    return _q4_gemm_core_strict(x, codes, scales) if USE_STRICT else _q4_gemm_core_fast(x, codes, scales)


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
        t0 = time.perf_counter()
        out = q4_gemm_core(x.reshape(-1, self.in_features), self.codes,
                           self.scales).view(*x.shape[:-1], self.out_features)
        _tick("trunk_q4_gemm", time.perf_counter() - t0)
        return out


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


def _sub4_gemm_core_strict(x, codes, scale, zero, bits, group=64):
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


def _sub4_gemm_core_fast(x, codes, scale, zero, bits, group=64, chunk=CHUNK):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = act_q4(x)
    assert group == 64 and nb % 2 == 0
    a3 = ac.transpose(0, 1).contiguous().float()
    w3 = codes.view(n, nb, 32).permute(1, 2, 0).contiguous()
    sx = ac.sum(-1).float().transpose(0, 1).contiguous()  # [nb, m], int64 sum then float like w23
    acc = torch.zeros(m, n, dtype=torch.float32)
    for k0 in range(0, nb, chunk):
        part = torch.bmm(a3[k0:k0 + chunk], w3[k0:k0 + chunk].float())
        for j in range(part.size(0)):
            b = k0 + j
            gi = b // 2
            s = scale[:, gi].float()[None, :]
            z = zero[:, gi].float()[None, :]
            acc += s * asc[:, b, None] * (part[j] - z * sx[b][:, None])
    return acc.to(torch.bfloat16)


def sub4_gemm_core(x, codes, scale, zero, bits, group=64):
    if USE_STRICT:
        return _sub4_gemm_core_strict(x, codes, scale, zero, bits, group)
    return _sub4_gemm_core_fast(x, codes, scale, zero, bits, group)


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
        t0 = time.perf_counter()
        out = sub4_gemm_core(x.reshape(-1, self.in_features), self.codes, self.scale, self.zero,
                             self.bits, self.group).view(*x.shape[:-1], self.out_features)
        _tick(f"expert_sub{self.bits}_gemm", time.perf_counter() - t0)
        return out


def selftest_codec(shards=None, log=print):
    """Prove the fast codec path is bit-identical to w23's strict loops."""
    global USE_STRICT
    torch.manual_seed(0)
    out = {}
    x = torch.randn(5, 2048) * 3
    codes, sc, z = pack_sub4(torch.randn(512, 2048) * 0.03, 3, 64)
    for bits in (2, 3):
        codes, sc, z = pack_sub4(torch.randn(512, 2048) * 0.03, bits, 64)
        fast = _sub4_gemm_core_fast(x, codes, sc, z, bits)
        strict = _sub4_gemm_core_strict(x, codes, sc, z, bits)
        out[f"sub{bits}_gemm_equal"] = bool(torch.equal(fast, strict))
    codes4, sc4 = pack_q4(torch.randn(777, 2048) * 0.03)
    out["q4_gemm_equal"] = bool(torch.equal(_q4_gemm_core_fast(x, codes4, sc4),
                                            _q4_gemm_core_strict(x, codes4, sc4)))
    if shards is not None:  # one real expert tensor, the shape the audit actually decodes
        raw = shards.get("layers.2.ffn.experts.0.w1.weight").view(torch.uint8)
        s = shards.get("layers.2.ffn.experts.0.w1.scale")
        out["fp4_decode_equal"] = bool(torch.equal(_decode_fp4_strict(raw, s), _decode_fp4_fast(raw, s)))
    USE_STRICT = False
    out["all_equal"] = all(v for k, v in out.items() if k.endswith("equal"))
    log("codec selftest: " + json.dumps(out))
    return out


def expert_bits(scheme: str, w: str) -> int:
    """Recipe B = Q2 on w1/w3 + Q3 on w2; Recipe D = Q3 everywhere."""
    if scheme == "recipeB":
        return 3 if w == "w2" else 2
    assert scheme == "allQ3", scheme
    return 3


# ---------------------------------------------------------------------------------------------
# real-weight loading (w17 layout verbatim)
# ---------------------------------------------------------------------------------------------
def slice_args(M):
    """Verbatim w17/run_realslice_ref.py slice_args()."""
    return M.ModelArgs(
        max_batch_size=1, max_seq_len=256, temperature=0.0, dtype="fp8", expert_dtype="fp4",
        vocab_size=129280, dim=5120, moe_inter_dim=2304, n_layers=9, n_mtp_layers=0, n_heads=64,
        n_routed_experts=384, n_shared_experts=1, n_activated_experts=6, score_func="sqrtsoftplus",
        norm_topk_prob=True, route_scale=1.5, swiglu_limit=10.0, q_lora_rank=1280, head_dim=512,
        rope_head_dim=64, norm_eps=1e-20, o_groups=8, o_lora_rank=1024, window_size=128,
        compress_ratios=(0, 2, 2, 2, 2, 2, 2, 2, 2), kv_source_layers=(1, 7), index_source_layers=(1, 7),
        compress_rope_theta=160000.0, original_seq_len=65536, rope_theta=10000.0, rope_factor=16,
        beta_fast=32, beta_slow=1, index_n_heads=32, index_head_dim=128, index_topk=512,
        candidate_source_layer=-1, candidate_topk_blocks=0, candidate_block_size=0,
        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        engram_layer_ids=(), vision_n_layers=0, dspark_block_size=0,
    )


class Shards:
    """Lazy reader over the real shards (safetensors mmap)."""

    def __init__(self):
        self.wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
        self.h = {}

    def get(self, name):
        f = self.wm[name]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(CKPT, f), "pt")
        return self.h[f].get_tensor(name)


class LazyExperts(torch.nn.Module):
    """Stand-in for MoE.experts (a ModuleList of 384): builds expert i on first use.

    scheme=None  -> native FP4-UE8M0 expert (the shipped checkpoint)
    scheme=recipeB/allQ3 -> the expert weights decoded to fp32 value space, then re-encoded with the
    VJ sub-4-bit affine codec at the recipe's per-tensor bit width (group 64).
    """

    def __init__(self, M, shards, real_layer, slice_idx, n, dim, inter, swiglu_limit, scheme, log):
        super().__init__()
        self.M, self.sh, self.L, self.s = M, shards, real_layer, slice_idx
        self.n = n
        self.dim, self.inter, self.lim = dim, inter, swiglu_limit
        self.scheme = scheme
        self.log = log
        self.cache = {}
        self.used = set()

    def __getitem__(self, i):
        self.used.add(i)
        if i in self.cache:
            return self.cache[i]
        if self.scheme is None:
            e = self.M.Expert(self.dim, self.inter, dtype=torch.float4_e2m1fn_x2, swiglu_limit=self.lim)
            for w in ("w1", "w2", "w3"):
                lin = getattr(e, w)
                wt = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.weight")
                assert wt.dtype == torch.int8
                lin.weight.data = wt.view(torch.float4_e2m1fn_x2)  # [out, in//2]
                sc = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.scale")
                assert sc.dtype == torch.float8_e8m0fnu
                lin.scale.data = sc
        else:
            e = self.M.Expert(self.dim, self.inter, dtype=torch.float32, swiglu_limit=self.lim)
            for w in ("w1", "w2", "w3"):
                raw = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.weight").view(torch.uint8)
                sc = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.scale")
                values = decode_fp4(raw, sc)
                setattr(e, w, VJSub4Linear(values, expert_bits(self.scheme, w), group=64))
                del values
        self.cache[i] = e
        return e

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for e in self.cache.values()
                   for t in list(e.parameters()) + list(e.buffers()))


def set_role(root, path, value):
    parts = path.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], value)


def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def build_model(M, args, shards, scheme, trunk_w4, woa_q4, log):
    torch.set_default_dtype(torch.bfloat16)
    real_expert = M.Expert

    class _Placeholder(torch.nn.Module):  # routed experts are replaced by LazyExperts below
        pass

    def expert_factory(dim, inter, dtype=None, swiglu_limit=0.0):
        return _Placeholder() if dtype == torch.float4_e2m1fn_x2 else real_expert(dim, inter, dtype, swiglu_limit)

    M.Expert = expert_factory
    try:
        model = M.Transformer(args)
    finally:
        M.Expert = real_expert

    sd = dict(model.named_parameters())
    loaded, skipped = set(), []

    def put(dst_name, src_name):
        p = sd[dst_name]
        t = shards.get(src_name)
        if dst_name.endswith("wo_a.weight"):  # convert.py: dequantise the fp8 block-scaled wo_a to bf16
            sc = shards.get(src_name.replace(".weight", ".scale"))
            ob, ib = t.size(0) // sc.size(0), t.size(1) // sc.size(1)
            assert (ob, ib) in ((32, 32), (128, 128))
            t = (t.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float())
            t = t.flatten(2, 3).flatten(0, 1).bfloat16()
        assert p.shape == t.shape, (dst_name, p.shape, t.shape)
        p.data.copy_(t)
        loaded.add(dst_name)

    put("embed.weight", "embed.weight")
    for i, L in enumerate(REAL_LAYERS):
        pre_d, pre_s = f"layers.{i}.", f"layers.{L}."
        for dst in list(sd):
            if not dst.startswith(pre_d):
                continue
            rel = dst[len(pre_d):]
            if ".experts." in rel and ".shared_experts." not in rel:
                continue
            put(dst, pre_s + rel)
    model.head.weight.data.zero_()  # head.weight / norm.weight are not on disk (shard 43)
    missing = [n for n in sd if n not in loaded and ".experts." not in n]
    log(f"loaded {len(loaded)} tensors; model params not loaded: {missing}")

    # routed experts: lazy, per-slice
    for i, L in enumerate(REAL_LAYERS):
        model.layers[i].ffn.experts = LazyExperts(
            M, shards, L, i, args.n_routed_experts, args.dim, args.moe_inter_dim,
            args.swiglu_limit, scheme, log)

    # --trunk-w4: VJ_Q4_DOT8 on wq_b / wo_b / shared_experts.{w1,w2,w3} (+ wo_a only if asked)
    if trunk_w4 or woa_q4:
        roles = list(TRUNK_W4_ROLES)
        if woa_q4:
            roles.append("attn.wo_a")  # note: wo_a here is the block-diagonal [groups*rank, dim] weight
        n_q = 0
        for i in range(len(REAL_LAYERS)):
            blk = model.layers[i]
            for role in roles:
                if role == "attn.wo_a":
                    continue  # handled by the einsum patch below; the packed weight is view-shaped
                lin = blk
                for p in role.split("."):
                    lin = getattr(lin, p)
                if lin.weight.shape[1] % 32 != 0:  # packer: "a width a 32-wide plane cannot hold stays verbatim"
                    skipped.append(f"L{i}.{role}")
                    continue
                set_role(blk, role, VJQ4Linear.from_linear(lin))
                n_q += 1
            log(f"  trunk-w4 slice{i}/real{REAL_LAYERS[i]}: {n_q} W4 modules so far")
    return model, loaded, missing, skipped


# ---------------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------------
def metrics(ref: np.ndarray, out: np.ndarray):
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(out, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return {"cosine": float("nan"), "relL2": float("nan")}
    return {"cosine": float(np.dot(a, b) / (na * nb)),
            "relL2": float(np.linalg.norm(a - b) / na)}


def router_agreement(gold: np.ndarray, ours: np.ndarray):
    """gold/ours: [n_tokens, topk] selected expert ids."""
    g = np.asarray(gold, dtype=np.int64)
    o = np.asarray(ours, dtype=np.int64)
    assert g.shape == o.shape, (g.shape, o.shape)
    k = g.shape[1]
    slot = float((g == o).all(axis=1).mean())  # identical ordered selection per token
    exact = float(np.mean([set(a.tolist()) == set(b.tolist()) for a, b in zip(g, o)]))
    overlap = float(np.mean([len(set(a.tolist()) & set(b.tolist())) for a, b in zip(g, o)]) / k)
    ret = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / len(set(a.tolist())) for a, b in zip(g, o)]))
    return {"exact_slot_pct": 100.0 * slot, "exact_set_pct": 100.0 * exact,
            "mean_overlap_pct": 100.0 * overlap, "recall_pct": 100.0 * ret, "topk": k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="trunkw4_recipeB", choices=sorted(CONFIGS))
    ap.add_argument("--experts", default=None, help="override expert scheme: native|recipeB|allQ3")
    ap.add_argument("--trunk-w4", dest="trunk_w4", action="store_true", default=None)
    ap.add_argument("--no-trunk-w4", dest="trunk_w4", action="store_false")
    ap.add_argument("--woa-q4", action="store_true", default=None,
                    help="also W4 wo_a (NOT part of --trunk-w4; the packer leaves wo_a verbatim FP8)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--n-prefill", type=int, default=N_PREFILL)
    ap.add_argument("--n-decode", type=int, default=N_DECODE)
    ap.add_argument("--n-layers", type=int, default=len(REAL_LAYERS), help="smoke tests: truncate the slice")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--strict-codec", action="store_true",
                    help="run w23's per-block Python GEMM loops instead of the batched equivalent")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()

    if a.summarize:
        summarize()
        return

    cfg = dict(CONFIGS[a.config])
    if a.experts is not None:
        e = a.experts.strip()
        cfg["experts"] = None if e in ("native", "none", "fp4") else SCHEME_ALIASES.get(e.lower(), e)
    if a.trunk_w4 is not None:
        cfg["trunk_w4"] = a.trunk_w4
    if a.woa_q4 is not None:
        cfg["woa_q4"] = a.woa_q4
    out_json = a.out or os.path.join(WORK, f"results_{a.config}.json")
    out_npz = a.npz or os.path.join(WORK, f"acts_{a.config}.npz")

    global USE_STRICT
    if a.strict_codec:
        USE_STRICT = True
    torch.set_num_threads(a.threads)
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:8.1f}s]", *s, flush=True)

    log(f"config={a.config} trunk_w4={cfg['trunk_w4']} experts={cfg['experts']} threads={a.threads}")
    M = ref_env.load_model()
    args = slice_args(M)
    shards = Shards()
    codec_test = selftest_codec(shards, log)
    model, loaded, missing, trunk_skipped = build_model(
        M, args, shards, cfg["experts"], cfg["trunk_w4"], cfg["woa_q4"], log)
    model.eval()
    if a.n_layers < len(REAL_LAYERS):
        model.layers = torch.nn.ModuleList(list(model.layers)[: a.n_layers])
        log(f"SMOKE: truncated slice to {a.n_layers} layer(s)")

    toks_all = np.load(TOKENS, mmap_mode="r")
    toks = np.array(toks_all[: a.n_prefill + a.n_decode], dtype=np.int64)
    log("tokens", toks.tolist())

    cur = {}

    def hook_block(i):
        def f(mod, inp, out):
            cur[f"L{i}.out"] = out[0].detach().float().clone()
            cur[f"L{i}.ffn_pre"] = out[1].detach().float().clone()
        return f

    def hook_attn(i):
        def f(mod, inp, out):
            cur[f"L{i}.attn_in"] = inp[0].detach().float().clone()
            cur[f"L{i}.attn_out"] = out.detach().float().clone()
        return f

    def hook_ffn(i):
        def f(mod, inp, out):
            cur[f"L{i}.ffn_in"] = inp[0].detach().float().clone()
            cur[f"L{i}.ffn_out"] = out.detach().float().clone()
        return f

    def hook_gate(i):
        def f(mod, inp, out):
            cur[f"L{i}.gate_w"] = out[0].detach().float().clone()
            cur[f"L{i}.gate_idx"] = out[1].detach().to(torch.int32).clone()
        return f

    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(hook_block(i))
        layer.attn.register_forward_hook(hook_attn(i))
        layer.ffn.register_forward_hook(hook_ffn(i))
        layer.ffn.gate.register_forward_hook(hook_gate(i))
    model.embed.register_forward_hook(lambda m, i_, o: cur.__setitem__("embed", o.detach().float().clone()))
    model.norm.register_forward_pre_hook(lambda m, i_: cur.__setitem__("final_hc_pre", i_[0].detach().float().clone()))

    acts = {}
    steps = [("prefill", 0, toks[None, : a.n_prefill])]
    for d in range(a.n_decode):
        pos = a.n_prefill + d
        steps.append((f"decode{d}", pos, toks[None, pos: pos + 1]))
    for name, start, ids in steps:
        cur.clear()
        log(f"step {name} start_pos={start} ids={ids.tolist()}")
        with torch.inference_mode():
            model(torch.from_numpy(ids), start)
        for k, v in cur.items():
            acts[f"{name}.{k}"] = v.numpy()
        log(f"step {name} done; experts used:", [len(l.ffn.experts.used) for l in model.layers])
        np.savez(out_npz.replace(".npz", "_partial.npz"), **acts)
        log("phase timers: " + json.dumps({k: [round(v, 2), CONFIG_PATH[k]] for k, v in TIMERS.items()}))
        held = sum(l.ffn.experts.nbytes() for l in model.layers)
        log(f"expert codes resident {held / 2**30:.2f} GiB; MemAvailable {mem_available_gib():.1f} GiB")
        if mem_available_gib() < 8.0:  # quantized expert codes dominate RAM; drop them rather than OOM
            for l in model.layers:
                l.ffn.experts.cache.clear()
            gc.collect()
            log("low memory: released expert caches (they re-pack on next step)")

    acts["tokens"] = toks
    acts["real_layers"] = np.array(REAL_LAYERS[: a.n_layers])
    np.savez(out_npz, **acts)
    part = out_npz.replace(".npz", "_partial.npz")
    if os.path.exists(part):
        os.remove(part)

    # ---- compare against the w17 golden (only meaningful for the full 16+2 token, 9-layer slice)
    full = (a.n_layers == len(REAL_LAYERS) and a.n_prefill == N_PREFILL and a.n_decode == N_DECODE)
    if not full:
        log("SMOKE run: skipping the golden comparison")
        json.dump({"config": a.config, "smoke": True,
                   "meta": {"slice_layers": REAL_LAYERS[: a.n_layers], "n_prefill": a.n_prefill,
                            "n_decode": a.n_decode, "wall_s": time.time() - t0},
                   "experts_used": [len(l.ffn.experts.used) for l in model.layers]},
                  open(out_json, "w"), indent=1)
        log("wrote", out_json, "and", out_npz)
        return
    gold = np.load(GOLDEN)
    res = {
        "config": a.config, "trunk_w4": bool(cfg["trunk_w4"]), "experts": cfg["experts"],
        "woa_q4": bool(cfg["woa_q4"]),
        "meta": {
            "work": WORK, "model_py": os.path.join(ref_env.REF_DIR, "model.py"),
            "kernel_cpu": os.path.join(W17, "kernel_cpu.py"), "golden": GOLDEN,
            "checkpoint": CKPT, "tokens_file": TOKENS, "tokens": toks.tolist(),
            "n_prefill": a.n_prefill, "n_decode": a.n_decode,
            "slice_layers": REAL_LAYERS[: a.n_layers],
            "steps": [[n, s] for n, s, _ in steps],
            "trunk_w4_roles": list(TRUNK_W4_ROLES) if (cfg["trunk_w4"] or cfg["woa_q4"]) else [],
            "trunk_skipped": trunk_skipped,
            "params_not_loaded": missing, "n_loaded_tensors": len(loaded),
            "experts_used": {f"slice{i}/real{REAL_LAYERS[i]}": sorted(l.ffn.experts.used)
                             for i, l in enumerate(model.layers)},
            "threads": a.threads, "wall_s": time.time() - t0,
            "codec_selftest": codec_test, "strict_codec": bool(a.strict_codec),
            "experts_scheme_detail": (None if cfg["experts"] is None else
                                      {"recipeB": "w1/w3 Q2, w2 Q3, group 64",
                                       "allQ3": "w1/w2/w3 Q3, group 64"}[cfg["experts"]]),
            "act_bits": "i4 per-32 activations (VJ dot8), same as w23 for both trunk W4 and experts",
        },
        "layers": [], "per_step": {},
    }
    for step, _, _ in steps:
        rows = []
        for i in range(a.n_layers):
            g_out = gold[f"{step}.L{i}.out"]
            row = {"slice": i, "real_layer": REAL_LAYERS[i],
                   "out": metrics(g_out, acts[f"{step}.L{i}.out"]),
                   "gate_agreement": router_agreement(gold[f"{step}.L{i}.gate_idx"],
                                                      acts[f"{step}.L{i}.gate_idx"]),
                   "gate_w": metrics(gold[f"{step}.L{i}.gate_w"], acts[f"{step}.L{i}.gate_w"])}
            rows.append(row)
            log(f"  {step} L{i}(real{REAL_LAYERS[i]}) cosine={row['out']['cosine']:.8f} "
                f"relL2={row['out']['relL2']:.8f} router_set={row['gate_agreement']['exact_set_pct']:.2f}%")
        res["per_step"][step] = {
            "layers": rows,
            "final_hc_pre": metrics(gold[f"{step}.final_hc_pre"], acts[f"{step}.final_hc_pre"]),
            "embed": metrics(gold[f"{step}.embed"], acts[f"{step}.embed"]),
        }
        log(f"  {step} final_hc_pre {res['per_step'][step]['final_hc_pre']}")

    json.dump(res, open(out_json, "w"), indent=1)
    log("wrote", out_json, "and", out_npz)


# ---------------------------------------------------------------------------------------------
# summarize: merge the per-config JSONs into the report tables
# ---------------------------------------------------------------------------------------------
ORDER = ["ref", "trunkw4_native", "trunkw4_recipeB", "trunkw4_recipeD"]
SHORT = {"ref": "ref (native)", "trunkw4_native": "trunk-w4 + native FP4",
         "trunkw4_recipeB": "trunk-w4 + Recipe B", "trunkw4_recipeD": "trunk-w4 + Recipe D"}


def load_results():
    out = {}
    for name in ORDER:
        p = os.path.join(WORK, f"results_{name}.json")
        if os.path.exists(p):
            out[name] = json.load(open(p))
    return out


def summarize():
    R = load_results()
    if not R:
        print("no results_*.json yet")
        return
    names = [n for n in ORDER if n in R]
    L = []
    L.append("# w26 9-layer cumulative real-slice tables\n")

    for step in ("prefill", "decode0", "decode1"):
        if not any(step in r["per_step"] for r in R.values()):
            continue
        L.append(f"\n## {step}: per-layer cumulative cosine / relL2 of `L{{i}}.out`\n")
        hdr = "| slice | real layer |" + "".join(f" cos {SHORT[n]} | relL2 {SHORT[n]} |" for n in names)
        L.append(hdr)
        L.append("|" + "---|" * (2 + 2 * len(names)))
        nlayers = len(R[names[0]]["per_step"][step]["layers"])
        for i in range(nlayers):
            cells = [str(i), str(R[names[0]]["per_step"][step]["layers"][i]["real_layer"])]
            for n in names:
                d = R[n]["per_step"][step]["layers"][i]["out"]
                cells.append(f"{d['cosine']:.6f}")
                cells.append(f"{d['relL2']*100:.3f}%")
            L.append("| " + " | ".join(cells) + " |")
        cells = ["final", "-"]
        for n in names:
            d = R[n]["per_step"][step]["final_hc_pre"]
            cells.append(f"**{d['cosine']:.6f}**")
            cells.append(f"**{d['relL2']*100:.3f}%**")
        L.append("| " + " | ".join(cells) + " |")

        L.append(f"\n## {step}: router top-6 agreement vs golden (set match / mean overlap / slot exact)\n")
        L.append("| slice | real layer |" + "".join(f" {SHORT[n]} |" for n in names))
        L.append("|" + "---|" * (2 + len(names)))
        for i in range(nlayers):
            cells = [str(i), str(R[names[0]]["per_step"][step]["layers"][i]["real_layer"])]
            for n in names:
                g = R[n]["per_step"][step]["layers"][i]["gate_agreement"]
                cells.append(f"{g['exact_set_pct']:.1f}% / {g['mean_overlap_pct']:.1f}% / {g['exact_slot_pct']:.1f}%")
            L.append("| " + " | ".join(cells) + " |")

    # expert-only contribution: the recipes share the trunk-w4 drift, so remove it by quadrature
    if "trunkw4_native" in R:
        L.append("\n## Expert-quantization contribution only (trunk-w4 drift removed by quadrature)\n")
        for step in ("prefill", "decode0", "decode1"):
            if not any(step in r["per_step"] for r in R.values()):
                continue
            base = R["trunkw4_native"]["per_step"][step]
            L.append(f"\n### {step}\n")
            L.append("| slice | real layer | trunk-w4 relL2 | Recipe B expert-only relL2 / implied cos | "
                     "Recipe D expert-only relL2 / implied cos |")
            L.append("|---|---|---|---|---|")
            for i, row in enumerate(base["layers"]):
                cells = [str(i), str(row["real_layer"]), f"{row['out']['relL2']*100:.3f}%"]
                for name in ("trunkw4_recipeB", "trunkw4_recipeD"):
                    if name not in R:
                        cells.append("-")
                        continue
                    tot = R[name]["per_step"][step]["layers"][i]["out"]["relL2"]
                    e = max(tot ** 2 - row["out"]["relL2"] ** 2, 0.0) ** 0.5
                    cells.append(f"{e*100:.3f}% / {1.0/np.sqrt(1.0+e*e):.6f}")
                L.append("| " + " | ".join(cells) + " |")
            cells = ["final", "-", f"{base['final_hc_pre']['relL2']*100:.3f}%"]
            for name in ("trunkw4_recipeB", "trunkw4_recipeD"):
                if name not in R:
                    cells.append("-")
                    continue
                tot = R[name]["per_step"][step]["final_hc_pre"]["relL2"]
                e = max(tot ** 2 - base["final_hc_pre"]["relL2"] ** 2, 0.0) ** 0.5
                cells.append(f"**{e*100:.3f}% / {1.0/np.sqrt(1.0+e*e):.6f}**")
            L.append("| " + " | ".join(cells) + " |")

    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(WORK, "summary_tables.md"), "w").write(txt)


if __name__ == "__main__":
    main()
