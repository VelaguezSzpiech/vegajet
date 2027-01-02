"""Independent CPU-only audit of torchspec.vegajet.nano_readout and cli.py.
Uses small synthetic tensors and checks real load_data/pack/unquant/serialize/GPU memory math.
ZERO user text, ZERO token content, ZERO GPU usage.
"""
import hashlib
import json
import os
import struct
import sys
import types
from pathlib import Path

os.environ["VJ_ALLOW_GPU"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, "/srv/dev/projects/torchspec-nano-offline")

import numpy as np
import torch
torch.set_num_threads(1)

from torchspec.vegajet import nano_readout as nr
from torchspec.vegajet.presets import load_fleet_registry
from torchspec.vegajet.qat import fake_quant_weight
from torchspec.vegajet.trainer import _resolve_dtype

TMP = Path("/srv/dev-bulk/builds/m5n/fast/agents/s5review/tmp")
TMP.mkdir(exist_ok=True)
GGUF_PATH = next(Path("/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4").glob("*.gguf"))

print("=== 1. Check _resolve_dtype vs spec5/native ===")
print("CPU bfloat16 ->", _resolve_dtype("bfloat16", torch.device("cpu")))
print("CPU float32  ->", _resolve_dtype("float32", torch.device("cpu")))
print("CPU float16  ->", _resolve_dtype("float16", torch.device("cpu")))
print("NOTE: spec5/native passes --dtype bfloat16 for both cpu and live!")
print("  On CPU: _resolve_dtype('bfloat16', cpu) returns torch.bfloat16 != torch.float32 -> ValueError: native precision")
print("  On MI50 gfx906: _resolve_dtype('bfloat16', cuda) auto-converts to float16 ONLY if torch.version.hip and arch startswith('gfx906').")

print("\n=== 2. Check pack() vs fake_quant_weight() vs unquant() edge cases ===")
rng = np.random.default_rng(12345)
cases = {
    "normal": rng.normal(0, 0.02, (8, nr.D)).astype(np.float32),
    "all_zeros": np.zeros((4, nr.D), dtype=np.float32),
    "mixed_zero_blocks": np.concatenate([np.zeros((2, nr.D), dtype=np.float32), rng.normal(0, 1e-2, (2, nr.D)).astype(np.float32)], axis=0),
    "tiny_subnormal_scale": np.full((2, nr.D), 1e-6, dtype=np.float32),
    "ultra_tiny_underflow": np.full((2, nr.D), 1e-8, dtype=np.float32),
    "large_near_fp16_max": np.full((2, nr.D), 60000.0 * 127.0, dtype=np.float32),
    "exact_half_ties": (np.arange(nr.D, dtype=np.float32) % 4 - 1.5).reshape(1, nr.D) * 0.1,
}
for name, arr in cases.items():
    t = torch.from_numpy(arr.copy())
    fq = fake_quant_weight(t, "q8_0", group_size=32).detach().numpy()
    pk = nr.pack(arr)
    uq = nr.unquant(pk)
    eq = np.array_equal(fq, uq)
    maxdiff = float(np.max(np.abs(fq - uq)))
    d_fp16 = pk[:, :, :2].copy().view("<f2")
    print(f"  {name:24s}: exact_eq={eq} maxdiff={maxdiff:.3e} d_finite={bool(np.isfinite(d_fp16).all())} uq_finite={bool(np.isfinite(uq).all())}")

# Test FP16 overflow in pack() directly!
overflow_arr = np.full((1, nr.D), 1e7, dtype=np.float32)
try:
    pk_ov = nr.pack(overflow_arr)
    d_ov = pk_ov[:, :, :2].copy().view("<f2")
    print(f"  overflow_1e7            : pack() did NOT raise! d_finite={bool(np.isfinite(d_ov).all())} d_val={d_ov[0,0,0]}")
    try:
        nr.unquant(pk_ov)
        print("    unquant() did NOT raise!")
    except ValueError as e:
        print(f"    unquant() raised ValueError: {e}")
except Exception as e:
    print(f"  overflow_1e7            : pack() raised {type(e).__name__}: {e}")

# Test pack() with exact round-half-away vs round-half-to-even difference vs ggml Q8_0
# ggml quantize_row_q8_0_ref uses roundf (half away from zero) or trunc(x + 0.5*sign)
x_tie = np.zeros((1, 32), dtype=np.float32)
x_tie[0, 0] = 127.0  # forces d = 1.0 exactly
x_tie[0, 1] = 2.5    # rint -> 2, ggml roundf -> 3
x_tie[0, 2] = 0.5    # rint -> 0, ggml roundf -> 1
x_tie[0, 3] = -2.5   # rint -> -2, ggml roundf -> -3
x_tie_full = np.tile(x_tie, (1, nr.D // 32))
pk_tie = nr.pack(x_tie_full)
q_tie = pk_tie[0, 0, 2:].view(np.int8)[:4].tolist()
print(f"  round_tie_test (d=1.0, x=[127, 2.5, 0.5, -2.5]): pack q={q_tie} (ggml roundf would be [127, 3, 1, -3])")

# Check ggml reference: d = max(|x|) / 127; id = d ? 1/d : 0; q = roundf(x * id)
# Compare numpy rint(w / d) vs ggml roundf(w * (1/d)) on 10,000 random blocks of real Q8 scale magnitude
rng2 = np.random.default_rng(7)
w_rand = rng2.normal(0, 0.015, (10000, 32)).astype(np.float32)
d_f16 = (np.max(np.abs(w_rand), axis=1, keepdims=True) / np.float32(127)).astype(np.float16).astype(np.float32)
inv_d = np.where(d_f16 != 0, np.float32(1.0) / np.where(d_f16 == 0, np.float32(1.0), d_f16), np.float32(0.0))
q_pack = np.clip(np.rint(w_rand / np.where(d_f16 == 0, np.float32(1.0), d_f16)), -127, 127).astype(np.int8)
# half away from zero:
prod = w_rand * inv_d
q_ggml = np.clip(np.where(prod >= 0, np.floor(prod + np.float32(0.5)), np.ceil(prod - np.float32(0.5))), -127, 127).astype(np.int8)
diff_q = np.abs(q_pack.astype(np.int16) - q_ggml.astype(np.int16))
print(f"  pack vs ggml_mul_invd on 320k random weights: differ={(diff_q>0).sum()} ({100*(diff_q>0).mean():.5f}%) max_code_diff={diff_q.max()}")

# Compare torch CPU vs numpy CPU fake_quant_weight vs pack on real weight delta
w_t = torch.from_numpy(w_rand.reshape(10000 // (nr.D // 32) if False else (10000, 32)))
# Reshape to (100, 3200) -> Wait D=3072 = 96*32
w_real_shape = rng2.normal(0, 0.015, (1536, nr.D)).astype(np.float32)
# Check with exact 3*group perturbation simulating QAT step
base_scale = (np.max(np.abs(w_real_shape.reshape(-1, 32)), axis=1, keepdims=True) / np.float32(127))
w_pert = w_real_shape + (rng2.uniform(-3, 3, w_real_shape.shape).astype(np.float32) * base_scale.reshape(1536, -1, 1).repeat(32, axis=2).reshape(1536, nr.D))
fq_t = fake_quant_weight(torch.from_numpy(w_pert), "q8_0", group_size=32).numpy()
uq_p = nr.unquant(nr.pack(w_pert))
print(f"  1536x3072 perturbed pack() vs torch CPU fake_quant_weight(): exact_eq={np.array_equal(fq_t, uq_p)} diff_count={(fq_t != uq_p).sum()}")

# Check simulated GPU rcp/mul vs div rounding discrepancy!
# On ROCm/HIP gfx906, x / scale in float32 can differ by 1 ULP from x86 IEEE div
x_mul = w_pert.reshape(-1, 32)
d_s = (np.max(np.abs(x_mul), axis=1, keepdims=True) / np.float32(127)).astype(np.float16).astype(np.float32)
safe = np.where(d_s == 0, np.float32(1.0), d_s)
q_div = np.clip(np.rint(x_mul / safe), -127, 127).astype(np.int8)
q_rcp = np.clip(np.rint(x_mul * (np.float32(1.0) / safe)), -127, 127).astype(np.int8)
print(f"  1536x3072 div vs mul-rcp (simulating GPU vs CPU 1-ULP diff): differ={(q_div!=q_rcp).sum()} weights!")

print("\n=== 3. Check serialize() format & header ===")
rows = np.arange(nr.S, dtype="<i4")
desc = {"readout_sha256": "00" * 32}
choice = np.array([1, 5, 100], dtype="<u4")
vals = np.zeros((3, nr.D // 32, 34), dtype=np.uint8)
out_q8 = TMP / "test_readout.q8"
if out_q8.exists():
    out_q8.unlink()
h_out = nr.serialize(out_q8, desc, rows, choice, vals)
raw = out_q8.read_bytes()
magic, s_val, d_val, n_rows, bbytes, map_sha, base_sha = nr.SCHEMA.unpack(raw[:nr.SCHEMA.size])
expected_size = nr.SCHEMA.size + len(choice) * 4 + len(choice) * (nr.D // 32) * 34
print(f"  magic={magic} S={s_val} D={d_val} n_rows={n_rows} bbytes={bbytes} size={len(raw)}=={expected_size} match={len(raw)==expected_size}")
assert hashlib.sha256(rows.astype("<u4").tobytes()).digest() == map_sha
assert bytes.fromhex(desc["readout_sha256"]) == base_sha
print("  serialize() header check: PASS")

# Check negative edge case: choice with 1536 rows vs cap 2048
print(f"  serialize() row cap=2048, train_readout row cap=1536 (1536*96*34 = {1536*96*34/2**20:.2f} MiB)")

print("\n=== 4. Test real nano_readout.train_readout(..., device='cpu', dtype='float32') ===")
reg = load_fleet_registry("/srv/dev/projects/torchspec-nano-offline/torchspec/vegajet/configs/vegajet_fleet.yaml")
args = types.SimpleNamespace(
    engine="nano",
    native_readout="/srv/dev-bulk/datasets/torchspec/nano-english/track5-native/native.json",
    data="/srv/dev-bulk/datasets/torchspec/nano-english/track1",
    target_head=str(GGUF_PATH),
    out=str(TMP / "should_not_exist"),
    device="cpu",
    dtype="float32",
    qat="q8_0",
    qat_group_size=32,
    freeze_router=True,
    gpuq=False,
    synthetic=False,
    continual=False,
    initial_draft=None,
    load_path=None,
    expert_qat=None,
    draft_config=None,
    vram_limit_gib=1.79,
    num_anchors=48,
    max_steps=900,
    epochs=3,
    lr=0.12,
    seed=502905,
)
res = nr.train_readout(args, reg)
print("  train_readout(cpu, float32) result:", json.dumps(res, indent=2))
assert not torch.cuda.is_initialized()

print("\n=== 5. Check real GPU memory budget for MI50 (vram_limit_gib=1.79 GiB) ===")
S, D, B_sz, K, M_train = nr.S, nr.D, 48, nr.K, res["updated_rows"]
gib = 2**30
screen_fp16 = S * D * 2
base_fp32 = M_train * D * 4
delta_fp32 = M_train * D * 4
delta_grad = M_train * D * 4
adam_m = M_train * D * 4
adam_v = M_train * D * 4
group_fp32 = M_train * (D // 32) * 4
# update() temporary + fake_quant_weight() intermediates:
# quantize_dequantize_weight creates: x (fp32), scale_fp16 (fp16), scale (fp32), safe_scale (fp32), q (fp32), result (fp32)
fq_temps = 4 * M_train * D * 4 + M_train * D * 2  # update + wq + (wq-w) + active + active.to(fp16) + q/x temp
# Forward pass activations for batch=48:
frozen_fp16 = B_sz * S * 2
pred_fp16 = B_sz * S * 2       # index_copy output
pred_fp32 = B_sz * S * 4       # pred.float()
lp_fp32 = B_sz * S * 4         # log_softmax(pred.float())
frozen_sm_fp32 = B_sz * S * 4  # softmax(frozen.float())
# Backward pass buffers for log_softmax + softmax + pred:
bwd_fp32 = 2 * B_sz * S * 4 + B_sz * S * 2
# PyTorch ROCm/HIP caching allocator context overhead is typically 0.25-0.6 GiB (rocBLAS workspace + HIP runtime)
persistent = screen_fp16 + base_fp32 + delta_fp32 + delta_grad + adam_m + adam_v + group_fp32
transient_fwd_bwd = fq_temps + frozen_fp16 + pred_fp16 + pred_fp32 + lp_fp32 + frozen_sm_fp32 + bwd_fp32
# Peak also includes initial loading buffer (1024*3072*4 = 12 MiB) and candidate check
print(f"  S={S}, D={D}, M_train={M_train}, batch={B_sz}")
print(f"  screen (fp16):         {screen_fp16/gib:.4f} GiB")
print(f"  trainable + Adam fp32: {(persistent - screen_fp16)/gib:.4f} GiB")
print(f"  persistent total:      {persistent/gib:.4f} GiB")
print(f"  transient fwd/bwd:     {transient_fwd_bwd/gib:.4f} GiB")
print(f"  tensor peak (no ctx):  {(persistent + transient_fwd_bwd)/gib:.4f} GiB")
print(f"  estimated w/ hip/rocBLAS caching allocator (1.2x-1.35x + ~64 MiB): {(persistent + transient_fwd_bwd)*1.25/gib + 0.064:.4f} GiB")
print(f"  budget limit:          1.7900 GiB")
print(f"  margin (tensor only):  {1.79 - (persistent + transient_fwd_bwd)/gib:.4f} GiB")
print(f"  NOTE: At step 1, `first`, `second`, `grad`, `fq_temps` are ALL live simultaneously; PLUS rocBLAS fp16 GEMM workspace (often 32-128 MiB on gfx906) and caching allocator fragmentation!")
print(f"  AND NOTE: `torch.cuda.max_memory_reserved()` includes ALL cached blocks including the 1024-row fp32 copy buffer used during screen init (12 MiB) + eval pass buffers!")
print("  AND CHECK: `nano_readout.py:217` caps `args.vram_limit_gib <= 1.8`, and `spec5/native` passes `--vram-limit-gib 1.79`!")

print("\n=== 6. Tiny CPU dry step of exact forward/loss/backward math ===")
# Verify gradient flows ONLY to delta and NOT to screen, and verify loss formula
g_h = torch.from_numpy(np.random.default_rng(1).normal(0, 1, (4, D)).astype(np.float32))
small_s = 256
small_choice = torch.tensor([0, 3, 7], dtype=torch.long)
small_screen = torch.randn(small_s, D, dtype=torch.float32)
small_base = small_screen[small_choice].clone()
small_group = small_base.view(-1, D//32, 32).abs().amax(2, keepdim=True).div(127)
small_delta = torch.zeros_like(small_base, requires_grad=True)
small_active = fake_quant_weight(small_base + (small_delta.view(-1, D//32, 32)*small_group).reshape_as(small_base), "q8_0", group_size=32)
frozen = g_h @ small_screen.T
updated = g_h @ small_active.T
pred = torch.index_copy(frozen, 1, small_choice, updated)
ids = torch.tensor([[0, 3, -1, 10], [3, 7, 1, -1], [7, 0, -1, -1], [0, 5, 2, -1]], dtype=torch.long)
lg = torch.tensor([[5.0, 4.0, 3.0, 2.0], [6.0, 5.0, 4.0, 1.0], [7.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]], dtype=torch.float32)
gold = torch.softmax(lg.masked_fill(ids < 0, -torch.inf), dim=1)
ix = ids.clamp(min=0)
lp = torch.log_softmax(pred.float(), dim=1)
ce = -(gold * lp.gather(1, ix)).sum(1)
hard = -lp.gather(1, ix[:, :1])[:, 0]
anchor_kl = -(torch.softmax(frozen.float(), dim=1) * lp).sum(1)
total_ce = 0.6 * ce + 0.25 * hard + 0.15 * anchor_kl
# Check exact match when delta == 0: ce(frozen, pred) == entropy(frozen)
ent = -(torch.softmax(frozen.float(), dim=1) * torch.log_softmax(frozen.float(), dim=1)).sum(1)
assert torch.allclose(anchor_kl, ent, atol=1e-5)
loss = total_ce.mean() + 0.01 * small_delta.square().mean()
loss.backward()
assert small_delta.grad is not None and torch.isfinite(small_delta.grad).all() and small_delta.grad.abs().max() > 0
assert small_screen.grad is None
# Check that masked (-1) entries receive ZERO gold mass
assert (gold[ids < 0] == 0).all()
assert torch.allclose(gold.sum(dim=1), torch.ones(4), atol=1e-6)
print("  small CPU forward/backward/masking check: PASS (loss=", float(loss), ", grad_absmax=", float(small_delta.grad.abs().max()), ")")

# Check a subtle bug: what if train_readout runs with `dtype=bfloat16` on CPU via spec5/native?
args_bad = types.SimpleNamespace(**{**vars(args), "dtype": "bfloat16"})
try:
    nr.train_readout(args_bad, reg)
    print("  BUG: bfloat16 on CPU did not fail!")
except ValueError as e:
    print(f"  REPRODUCED spec5/native-pre.json error: ValueError: {e}")

print("\nDONE")
