#!/usr/bin/env python3
"""Independent 3-way parity for kernel_cpu + UNMODIFIED model.py.   CPU only, no GPU, no tilelang.

  Run:  /srv/dev/opt/venvs/ds41-ref/bin/python -I test_kernel_cpu_parity.py

Part A  kernel_cpu vs independent float64 / numpy / brute-force references (kernel.py semantics)
Part B  3-way cross-check of model.py(+kernel_cpu) against the sibling workers' independent code
          B1 RoPE      vs w13-day1-guards  (numpy mirror AND their compiled C++ driver)     relL2 <= 1e-6
          B2 router    vs w3-router-mhc    (float64/float32 numpy AND their C++ binary)    relL2 <= 1e-6
          B3 DSpark    vs w6-dspark-m6     (numpy Markov/confidence/block-attention/drafter) relL2 <= 1e-6
Part C  REAL layers.0.ffn.experts.0.w1.{weight,scale} (I8 packed FP4 + F8_E8M0) vs convert.py

The two bf16 storage roundings of the GPU kernels (P before P@V, bf16 C/O tiles) can never match an fp32/fp64
reference to 1e-6, so for the 1e-6 gates they are switched off with kernel_cpu.EXACT_FP32 and their effect is
reported separately (default mode, bf16-faithful). Results -> parity_results.json
"""
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
from safetensors import safe_open

import kernel_cpu as K
import ref_env

W = "/srv/dev-bulk/builds/vj-ds41-1214"
RESULTS = {}
FAILS = []
GATE = 1e-6


def relL2(a, b):
    a = (a.detach().double().numpy() if torch.is_tensor(a) else np.asarray(a, dtype=np.float64)).ravel()
    b = (b.detach().double().numpy() if torch.is_tensor(b) else np.asarray(b, dtype=np.float64)).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def t2n(t):
    return t.detach().double().numpy()


def rec(name, value, ok, note=""):
    RESULTS[name] = {"value": value, "pass": bool(ok), "note": note}
    print(("PASS " if ok else "FAIL ") + f"{name:62s} {value if isinstance(value, str) else format(value, '.3e')}  {note}")
    if not ok:
        FAILS.append(name)


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # dataclasses needs the module registered
    spec.loader.exec_module(m)
    return m


M = ref_env.load_model()  # unmodified model.py running on kernel_cpu
torch.manual_seed(1214)
rng = np.random.default_rng(1214)


# =========================================================================================== Part A
def fp8_grid():
    """all non-negative finite e4m3fn values, decoded from the bit pattern (independent of torch's cast)."""
    vals = []
    for code in range(0x7F):  # 0x7F is NaN
        e, m = code >> 3, code & 7
        vals.append(m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return np.array(vals)


def ref_round_grid(a, grid, ties_even_code=True):
    """RNE onto a monotone code->value grid (grid[i] is code i). a >= 0 float64."""
    hi = np.clip(np.searchsorted(grid, a, side="left"), 1, len(grid) - 1)
    lo = hi - 1
    dlo, dhi = a - grid[lo], grid[hi] - a
    pick_hi = (dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0))
    code = np.where(pick_hi, hi, lo)
    return np.where(a > grid[-1], len(grid) - 1, code)


def ref_pow2_scale(amax32, inv32):
    y = (amax32.astype(np.float32) * np.float32(inv32)).astype(np.float32)
    m, e = np.frexp(y)  # y = m * 2**e, m in [0.5, 1)
    return np.ldexp(1.0, np.where(m == 0.5, e - 1, e)).astype(np.float64)


def part_a():
    print("== Part A: kernel_cpu vs independent references")
    # --- act_quant (ue8m0, block 32), non-inplace + inplace, bf16 input with wide dynamic range
    x = (torch.randn(37, 256) * torch.exp(torch.randn(37, 1) * 2)).bfloat16()
    x[0, :32] = 0
    x[1, :32] = 448.0 * 2.0**-3  # amax exactly on a power-of-two boundary
    y, s = K.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    xb = t2n(x).reshape(37, 8, 32)
    amax = np.maximum(np.abs(xb).max(-1), 1e-4)
    s_ref = ref_pow2_scale(amax, 1 / 448.0)
    rec("A1 act_quant ue8m0 scale == independent frexp pow2", float(np.abs(t2n(s.float()) - s_ref).max()), np.array_equal(t2n(s.float()), s_ref))
    q = np.clip(xb / s_ref[..., None], -448, 448)
    grid = fp8_grid()
    code = ref_round_grid(np.abs(q), grid)
    q_ref = np.sign(q) * grid[code]
    rec("A2 act_quant fp8 payload == brute-force RNE grid", float(np.abs(t2n(y.float()).reshape(37, 8, 32) - q_ref).max()),
        np.array_equal(t2n(y.float()).reshape(37, 8, 32), q_ref))
    xi = x.clone()
    K.act_quant(xi, 32, "ue8m0", torch.float8_e8m0fnu, True)
    dq_ref = (q_ref * s_ref[..., None]).reshape(37, 256)
    dq_ref_bf16 = torch.from_numpy(dq_ref).float().bfloat16()
    rec("A3 act_quant inplace == bf16(deq(q)*s)", float((xi.float() - dq_ref_bf16.float()).abs().max()), torch.equal(xi, dq_ref_bf16))
    # fp32-scale (non-pow2) path
    y2, s2 = K.act_quant(x, 128, None, torch.float32)
    amax2 = np.maximum(np.abs(t2n(x)).reshape(37, 2, 128).max(-1), 1e-4)
    s2_ref = (amax2.astype(np.float32) * np.float32(1 / 448.0)).astype(np.float64)
    rec("A4 act_quant fp32-scale path scale", float(np.abs(t2n(s2) - s2_ref).max()), np.array_equal(t2n(s2), s2_ref))

    # --- fp4_act_quant: e8m0 (indexer, block 32) and e4m3 (compressed KV, block 16)
    fp4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    xs = torch.randn(41, 128) * torch.exp(torch.randn(41, 1))
    xs = torch.cat([xs, torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25] * 16])]).bfloat16()
    xs[5, :32] = 0
    xi = xs.clone()
    K.fp4_act_quant(xi, 32, True)
    xb = t2n(xs).reshape(-1, 4, 32)
    am = np.maximum(np.abs(xb).max(-1), 6 * 2.0**-126)
    sr = ref_pow2_scale(am, 1 / 6.0)
    qq = np.clip(xb / sr[..., None], -6, 6)
    cc = ref_round_grid(np.abs(qq), fp4)
    ref = (np.sign(qq) * fp4[cc] * sr[..., None]).reshape(-1, 128)
    ref_b = torch.from_numpy(ref).float().bfloat16()
    rec("A5 fp4_act_quant e8m0 inplace == brute-force", float((xi.float() - ref_b.float()).abs().max()), torch.equal(xi, ref_b))
    yq, sq = K.fp4_act_quant(xs, 32)
    nib = yq.view(torch.uint8).numpy()
    lo, hi = nib & 15, nib >> 4
    dec = np.stack([np.where(lo & 8, -fp4[lo & 7], fp4[lo & 7]), np.where(hi & 8, -fp4[hi & 7], fp4[hi & 7])], -1).reshape(-1, 4, 32)
    rec("A6 fp4_act_quant packed payload (low nibble first)", float(np.abs(dec - np.sign(qq) * fp4[cc]).max()), np.array_equal(dec, np.sign(qq) * fp4[cc]))
    xk = (torch.randn(9, 512) * 3).bfloat16()
    xi = xk.clone()
    K.fp4_act_quant(xi, 16, True, scale_dtype=torch.float8_e4m3fn)
    xb = t2n(xk).reshape(9, 32, 16)
    am = np.maximum(np.abs(xb).max(-1), 6 * 2.0**-9)
    code = ref_round_grid(am / 6.0, grid)
    sr = grid[code]
    qq = np.clip(xb / sr[..., None], -6, 6)
    cc = ref_round_grid(np.abs(qq), fp4)
    ref_b = torch.from_numpy((np.sign(qq) * fp4[cc] * sr[..., None]).reshape(9, 512)).float().bfloat16()
    rec("A7 fp4_act_quant e4m3-scale(16) inplace == brute-force", float((xi.float() - ref_b.float()).abs().max()), torch.equal(xi, ref_b))

    # --- GEMMs (exact mode vs float64 of the dequantised operands; default mode reports bf16 effect)
    Mq, Kd, N = 11, 512, 160
    a = (torch.randn(Mq, Kd) * 2).bfloat16()
    aq, asc = K.act_quant(a, 32, "ue8m0", torch.float8_e8m0fnu)
    a_deq = (t2n(aq.float()).reshape(Mq, -1, 32) * t2n(asc.float())[..., None]).reshape(Mq, Kd)
    w = torch.randn(N, Kd)
    wb = w.view(N // 32, 32, Kd // 32, 32)
    sc = 2.0 ** torch.ceil(torch.log2(wb.abs().amax((1, 3)) / 448))
    W8 = (wb / sc[:, None, :, None]).to(torch.float8_e4m3fn).reshape(N, Kd)
    S8 = sc.to(torch.float8_e8m0fnu)
    w_deq = (t2n(W8.float()).reshape(N // 32, 32, Kd // 32, 32) * t2n(sc)[:, None, :, None]).reshape(N, Kd)
    ref = a_deq @ w_deq.T
    K.EXACT_FP32 = True
    c = K.fp8_gemm(aq, asc, W8, S8, torch.float8_e8m0fnu, block_size=32)
    rec("A8 fp8_gemm (exact mode) vs float64", relL2(c, ref), relL2(c, ref) <= GATE)
    K.EXACT_FP32 = False
    c = K.fp8_gemm(aq, asc, W8, S8, torch.float8_e8m0fnu, block_size=32)
    rec("A8b fp8_gemm default (bf16 C tile) vs float64", relL2(c, ref), relL2(c, ref) < 4e-3, "bf16 output rounding, informational (<4e-3)")
    # block 128 variant of the kernel (scale per 128x128)
    aq1, asc1 = K.act_quant(a, 128, "ue8m0", torch.float8_e8m0fnu)
    a1 = (t2n(aq1.float()).reshape(Mq, -1, 128) * t2n(asc1.float())[..., None]).reshape(Mq, Kd)
    w128 = torch.randn(256, Kd)
    wb = w128.view(2, 128, Kd // 128, 128)
    sc = 2.0 ** torch.ceil(torch.log2(wb.abs().amax((1, 3)) / 448))
    W88 = (wb / sc[:, None, :, None]).to(torch.float8_e4m3fn).reshape(256, Kd)
    wd = (t2n(W88.float()).reshape(2, 128, Kd // 128, 128) * t2n(sc)[:, None, :, None]).reshape(256, Kd)
    K.EXACT_FP32 = True
    c = K.fp8_gemm(aq1, asc1, W88, sc.to(torch.float8_e8m0fnu), torch.float8_e8m0fnu, block_size=128)
    K.EXACT_FP32 = False
    rec("A9 fp8_gemm block_size=128 (exact mode) vs float64", relL2(c, a1 @ wd.T), relL2(c, a1 @ wd.T) <= GATE)

    wq4, ws4 = K.fp4_act_quant(w, 32)  # random fp4 weights + e8m0 scale
    nib = wq4.view(torch.uint8).numpy()
    lo, hi = nib & 15, nib >> 4
    tab = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    w4 = np.stack([tab[lo], tab[hi]], -1).reshape(N, Kd) * np.repeat(t2n(ws4.float()), 32, 1)
    ref4 = a_deq @ w4.T
    K.EXACT_FP32 = True
    c4 = K.fp4_gemm(aq, asc, wq4, ws4, torch.float8_e8m0fnu, act_block_size=32)
    rec("A10 fp4_gemm act_block 32 (exact mode) vs float64", relL2(c4, ref4), relL2(c4, ref4) <= GATE)
    c4 = K.fp4_gemm(aq1, asc1, wq4, ws4, torch.float8_e8m0fnu, act_block_size=128)
    ref41 = a1 @ w4.T
    rec("A11 fp4_gemm act_block 128 (exact mode) vs float64", relL2(c4, ref41), relL2(c4, ref41) <= GATE)
    K.EXACT_FP32 = False

    # --- sparse_attn vs float64 softmax-with-sink (invalid idx = -1, empty row, >64 keys -> multi-block)
    b, m, h, d, n, topk = 2, 3, 8, 64, 200, 150
    q = torch.randn(b, m, h, d).bfloat16()
    kv = torch.randn(b, n, d).bfloat16()
    sink = torch.randn(h)
    idx = torch.randint(0, n, (b, m, topk), dtype=torch.int32)
    idx[0, 0, 10:30] = -1
    idx[1, 2, :] = -1  # all-invalid row
    idx[0, 1, 140:] = -1
    scale = d**-0.5

    def ref_sparse(q, kv, sink, idx, scale):
        out = np.zeros(q.shape)
        qn, kn = t2n(q), t2n(kv)
        for bi in range(q.shape[0]):
            for mi in range(q.shape[1]):
                ii = idx[bi, mi].numpy()
                ii = ii[ii >= 0]
                if len(ii) == 0:
                    continue
                sc_ = np.einsum("hd,nd->hn", qn[bi, mi], kn[bi, ii]) * scale
                mx = np.maximum(sc_.max(-1, keepdims=True), sink.numpy()[:, None].astype(np.float64))
                e = np.exp(sc_ - mx)
                den = e.sum(-1, keepdims=True) + np.exp(sink.numpy()[:, None] - mx)
                out[bi, mi] = (e / den) @ kn[bi, ii]
        return out

    ref = ref_sparse(q, kv, sink, idx, scale)
    K.EXACT_FP32 = True
    o = K.sparse_attn(q, kv, sink, idx, scale)
    rec("A12 sparse_attn (exact mode) vs float64 softmax+sink", relL2(o, ref), relL2(o, ref) <= GATE and np.all(t2n(o[1, 2]) == 0), "incl. 3 blocks, -1 slots, all-invalid row -> 0")
    K.EXACT_FP32 = False
    o = K.sparse_attn(q, kv, sink, idx, scale)
    rec("A12b sparse_attn default (bf16 P and O) vs float64", relL2(o, ref), relL2(o, ref) < 1e-2, "bf16 rounding of P and O, informational (<1e-2)")

    # --- hc_split_sinkhorn vs w6's numpy transcription, float64
    w6 = load_mod(f"{W}/w6-dspark-m6/dspark_ref.py", "w6_dspark_ref")
    mixes = torch.randn(3, 7, 24) * 2
    hs, hb = torch.rand(3) + 0.3, torch.randn(24) * 0.3
    p_, q_, c_ = K.hc_split_sinkhorn(mixes, hs, hb, 4, 20, 1e-6)
    pr, qr, cr = w6.hc_split_sinkhorn(t2n(mixes), t2n(hs), t2n(hb), 4, 20, 1e-6)
    e = max(relL2(p_, pr), relL2(q_, qr), relL2(c_, cr))
    rec("A13 hc_split_sinkhorn vs w6 numpy (float64)", e, e <= GATE, f"pre={relL2(p_, pr):.1e} post={relL2(q_, qr):.1e} comb={relL2(c_, cr):.1e}; col sums ~1: {float(np.abs(t2n(c_).sum(-2) - 1).max()):.1e}")


# =========================================================================================== Part B
def part_b1_rope():
    print("== B1 RoPE: model.py (precompute_freqs_cis/apply_rotary_emb) vs w13-day1-guards")
    w13 = load_mod(f"{W}/w13-day1-guards/test_rope_parity.py", "w13_rope")
    w13.DRIVER_BIN = f"{W}/w13-day1-guards/build/rope_parity_driver"  # their prebuilt binary, read-only use
    cases = [
        ("sliding (base 1e4, no YaRN)", dict(dim=64, base=10000.0, orig=0, factor=16.0, bf=32, bs=1), 8192),
        ("compressed (base 1.6e5, YaRN 16/65536)", dict(dim=64, base=160000.0, orig=65536, factor=16.0, bf=32, bs=1), 65536),
    ]
    for name, p, max_pos in cases:
        pos = np.array([0, 1, 2, 7, 4094, max_pos - 2, max_pos - 1] + list(rng.integers(0, max_pos, 57)), dtype=np.int64)
        heads, hd = 2, 512
        x = rng.standard_normal((len(pos), heads, hd)).astype(np.float32)
        table = M.precompute_freqs_cis.__wrapped__(p["dim"], max_pos, p["orig"], p["base"], p["factor"], p["bf"], p["bs"])
        # (1) table vs numpy mirror
        fr, cos_t, sin_t = w13.ref_freqs(p["dim"], max_pos, p["orig"], p["base"], p["factor"], p["bf"], p["bs"])
        e_tab = max(relL2(table.real.numpy(), cos_t), relL2(table.imag.numpy(), sin_t))
        # (2) model.py apply_rotary_emb (positions via table[pos]) vs C++ driver and numpy mirror
        xt = torch.from_numpy(x.copy()).unsqueeze(0)  # [1, rows, heads, hd]
        fc = table[torch.from_numpy(pos)]
        M.apply_rotary_emb(xt[..., -64:], fc)
        fwd_model = xt.clone()
        M.apply_rotary_emb(xt[..., -64:], fc, True)
        invf_cpp, fwd_cpp, inv_cpp = w13.run_driver(p, max_pos, hd, heads, pos, x)
        fwd_ref = w13.ref_apply_tail(x, pos, cos_t, sin_t, 64)
        e_fwd_cpp = relL2(fwd_model[0].numpy(), fwd_cpp)
        e_fwd_np = relL2(fwd_model[0].numpy(), fwd_ref)
        e_rt = relL2(xt[0].numpy(), x)  # inverse(forward(x)) == x
        e_inv_cpp = relL2(w13.ref_apply_tail(fwd_model[0].numpy(), pos, cos_t, sin_t, 64, inverse=True), inv_cpp)
        e = max(e_tab, e_fwd_cpp, e_fwd_np, e_rt)
        rec(f"B1 RoPE {name}", e, e <= GATE,
            f"table={e_tab:.1e} fwd/C++={e_fwd_cpp:.1e} fwd/np={e_fwd_np:.1e} inv-roundtrip={e_rt:.1e} (w13 C++ inv vs np-inv {e_inv_cpp:.1e})")


def part_b2_router():
    print("== B2 router: model.py Gate (sqrtsoftplus + noaux_tc) vs w3-router-mhc")
    w3 = load_mod(f"{W}/w3-router-mhc/test_router_parity.py", "w3_router")
    cpu_bin = f"{W}/w3-router-mhc/test_router_cpu"
    tmp = tempfile.mkdtemp(prefix="w17_router_")

    def run_cpp(logits, bias, top_k, route_scale=1.5):
        cin, cout = os.path.join(tmp, "c.in"), os.path.join(tmp, "c.out")
        n_tok, _, tk, stride = w3.write_case(cin, logits, bias, top_k=top_k, route_scale=route_scale)
        r = subprocess.run([cpu_bin, "router", cin, cout], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return w3.read_result(cout, n_tok, stride)

    def one(name, gate_module, x, bias_np, logits_np, top_k):
        with torch.no_grad():
            wts, idx = gate_module(x)
        wts, idx = t2n(wts), idx.numpy()
        ref_ids = np.zeros((x.shape[0], top_k), np.int64)
        ref_w = np.zeros((x.shape[0], top_k))
        ref32_w = np.zeros((x.shape[0], top_k))
        for t in range(x.shape[0]):
            i_, w_, _ = w3.ref_gate(logits_np[t], bias_np, top_k, route_scale=1.5, dt=np.float64)
            ref_ids[t], ref_w[t] = i_, w_
            _, w32, _ = w3.ref_gate(logits_np[t], bias_np, top_k, route_scale=1.5, dt=np.float32)
            ref32_w[t] = w32
        c_ids, c_w, _ = run_cpp(logits_np.astype(np.float32), bias_np.astype(np.float32), top_k)
        ids_ok = np.array_equal(idx, ref_ids) and np.array_equal(idx, c_ids)
        e64, e32, ecpp = relL2(wts, ref_w), relL2(wts, ref32_w), relL2(wts, c_w)
        e = max(e64, ecpp)
        rec(f"B2 router {name}", e, e <= GATE and ids_ok, f"ids identical (model/np/C++)={ids_ok} f64={e64:.1e} f32={e32:.1e} C++={ecpp:.1e}")

    # (a) synthetic: identity gate so logits == x exactly (384 experts, top-6, route_scale 1.5)
    args = M.ModelArgs(dim=384, n_routed_experts=384, n_activated_experts=6, route_scale=1.5, score_func="sqrtsoftplus")
    g = M.Gate(0, args)
    with torch.no_grad():
        g.weight.copy_(torch.eye(384))
        g.bias.copy_(torch.randn(384) * 0.5)
    x = torch.randn(200, 384) * 6.0
    x[0, 0], x[0, 1] = 200.0, -200.0  # softplus threshold branch
    one("384x6 identity-gate synthetic", g, x, t2n(g.bias), t2n(x.float()), 6)
    # (b) DSpark router shape 128x3
    args = M.ModelArgs(dim=128, n_routed_experts=8, n_activated_experts=2, dspark_n_routed_experts=128, dspark_n_activated_experts=3, n_layers=1, route_scale=1.5)
    g = M.Gate(1, args)  # layer_id >= n_layers -> mtp router config (128 experts, top-3)
    with torch.no_grad():
        g.weight.copy_(torch.eye(128))
        g.bias.copy_(torch.randn(128) * 0.5)
    x = torch.randn(120, 128) * 5.0
    one("128x3 (dspark/mtp router)", g, x, t2n(g.bias), t2n(x.float()), 3)
    # (c) REAL layer-2 gate weights (shard 05): logits computed by the model, reference fed the same logits
    sh = os.path.join(ref_env.CKPT_DIR, "model-00005-of-00048.safetensors")
    with safe_open(sh, "pt") as f:
        gw, gb = f.get_tensor("layers.2.ffn.gate.weight"), f.get_tensor("layers.2.ffn.gate.bias")
    args = M.ModelArgs(dim=5120, n_routed_experts=384, n_activated_experts=6, route_scale=1.5)
    g = M.Gate(1, args)
    with torch.no_grad():
        g.weight.copy_(gw.to(g.weight.dtype))
        g.bias.copy_(gb)
    x = torch.randn(64, 5120)
    logits = torch.nn.functional.linear(x.float(), g.weight.float())  # the model's own logits
    one("REAL layers.2.ffn.gate (384x6, bf16 weight, f32 bias)", g, x, t2n(gb), t2n(logits), 6)


def part_b3_dspark():
    print("== B3 DSpark: model.py DSparkBlock/forward_spec (+ kernel_cpu) vs w6-dspark-m6 numpy")
    w6 = load_mod(f"{W}/w6-dspark-m6/dspark_ref.py", "w6_dspark_ref")
    t6 = load_mod(f"{W}/w6-dspark-m6/test_dspark_parity.py", "w6_test")  # only its fixture builders are used
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        # ---- (a) block attention core: kernel_cpu.sparse_attn + model.apply_rotary_emb vs block_attention_core
        B, H, Dh, rd, N = 5, 8, 64, 16, 21
        q = torch.randn(1, B, H, Dh).bfloat16()
        keys = torch.randn(1, N, Dh).bfloat16()
        sink = torch.randn(H)
        topk = torch.arange(N, dtype=torch.int32).view(1, 1, -1).expand(1, B, -1).contiguous()
        freqs = M.precompute_freqs_cis(rd, 64, 0, 10000.0, 16, 32, 1)[3 : 3 + B]
        K.EXACT_FP32 = True
        o = K.sparse_attn(q, keys, sink, topk, Dh**-0.5)
        K.EXACT_FP32 = False
        o = o.float().clone()
        M.apply_rotary_emb(o[..., -rd:], freqs, True)
        cos, sin = w6.rope_tables(rd, 64, 10000.0)
        ref = w6.block_attention_core(t2n(q[0]), t2n(keys[0]), t2n(sink), cos[3 : 3 + B].astype(np.float64), sin[3 : 3 + B].astype(np.float64), Dh**-0.5, rd)
        rec("B3a block attention core (sparse_attn+inv RoPE) vs w6", relL2(o[0], ref), relL2(o[0], ref) <= GATE)

        # ---- (b) Markov head + confidence head: model.py modules vs markov_chain_ref
        V, R_, D, Bk = 96, 16, 64, 5
        mh = M.DSparkMarkovHead(V, R_)
        ch = M.DSparkConfidenceHead(D + R_)
        with torch.no_grad():
            mh.embed.weight.copy_(torch.randn(V, R_))
            mh.head.weight.copy_(torch.randn(V, R_) / 4)
            ch.proj.weight.copy_(torch.randn(1, D + R_) / 8)
        base = torch.randn(Bk, V)
        xh = torch.randn(Bk, D)
        anchor = 17
        out = [anchor]
        logits = base.clone()
        memb = []
        for i in range(Bk):
            bias, emb = mh(torch.tensor([out[i]]))
            logits[i] += bias[0]
            memb.append(emb[0])
            out.append(int(logits[i].argmax()))
        conf = ch(xh[None], torch.stack(memb)[None])[0]
        r_out, r_logits, r_conf = w6.markov_chain_ref(t2n(base), t2n(mh.head.weight), t2n(mh.embed.weight), anchor, t2n(xh), t2n(ch.proj.weight)[0])
        e = max(relL2(logits, r_logits), relL2(conf, r_conf))
        rec("B3b Markov logits + confidence head vs w6 markov_chain_ref", e, e <= GATE and out == list(r_out), f"ids equal={out == list(r_out)} logits={relL2(logits, r_logits):.1e} conf={relL2(conf, r_conf):.1e}")

        # ---- (c) full drafter forward_spec on w6's fixture
        cfg = w6.DSparkCfg(**t6.TINY)
        model, args = t6.build_reference(M, cfg)
        P = t6.extract_params(model, cfg)
        drafter = w6.DSparkDrafter(cfg, P)
        r2 = np.random.default_rng(7)
        S = 12  # > window 8: ring wrap
        nt = len(cfg.target_layers)
        mh0 = r2.standard_normal((1, S, nt * cfg.dim)).astype(np.float32)
        orig_aq = M.act_quant
        results = {}
        for variant in ("exact_math_no_aq", "real_kernel_cpu"):
            # reset the window caches / state of the (stateful) model and the reference between variants
            model, args = t6.build_reference(M, cfg)
            P = t6.extract_params(model, cfg)
            drafter = w6.DSparkDrafter(cfg, P)
            if variant == "exact_math_no_aq":
                # isolate act_quant's *intentional* fp8 fake-quant of kv / o (hard-wired in model.py, absent in the
                # unquantised numpy reference): identity here, everything else (sparse_attn, hc_split_sinkhorn,
                # fp32 linears, RoPE, routing, MoE, Markov, confidence) is the real kernel_cpu path.
                M.act_quant = lambda x, *a, **kw: x if (len(a) > 3 and a[3]) or kw.get("inplace") else (x, None)
                K.EXACT_FP32 = True
            else:
                M.act_quant = orig_aq
                K.EXACT_FP32 = False
            with torch.inference_mode():
                model.forward_spec(torch.tensor([17]), torch.from_numpy(mh0), 0)
            drafter.forward_spec(17, mh0[0], 0)
            worst_l, worst_c, ids_ok = 0.0, 0.0, True
            for step in range(4):
                sp = S + step
                mh1 = r2.standard_normal((1, 1, nt * cfg.dim)).astype(np.float32)
                last = int(r2.integers(0, cfg.vocab - 1))
                with torch.inference_mode():
                    ids, lg, cf = model.forward_spec(torch.tensor([last]), torch.from_numpy(mh1), sp)
                ref = drafter.forward_spec(last, mh1[0], sp)
                worst_l = max(worst_l, relL2(lg[0], ref["logits"]))
                worst_c = max(worst_c, relL2(cf[0], ref["confidence"]))
                ids_ok &= ids[0].tolist() == ref["output_ids"].tolist()
            results[variant] = (worst_l, worst_c, ids_ok)
        M.act_quant = orig_aq
        K.EXACT_FP32 = False
        wl, wc, ok = results["exact_math_no_aq"]
        rec("B3c forward_spec logits+conf, 4 decode steps (act_quant=id, exact mode)", max(wl, wc), max(wl, wc) <= GATE and ok, f"logits={wl:.1e} conf={wc:.1e} draft ids identical={ok}")
        wl, wc, ok = results["real_kernel_cpu"]
        rec("B3d forward_spec with REAL fp8 act_quant (informational)", max(wl, wc), True, f"logits={wl:.1e} conf={wc:.1e} ids identical={ok}; difference = the model's own fp8 fake-quant of kv/o, absent in the numpy ref")
    finally:
        torch.set_default_dtype(prev_dtype)
        K.EXACT_FP32 = False


# =========================================================================================== Part C
def part_c_real_fp4():
    print("== C real layers.0.ffn.experts.0.w1 (I8 packed FP4 + F8_E8M0) dequant vs convert.py")
    conv = load_mod(os.path.join(ref_env.REF_DIR, "convert.py"), "ds41_convert")
    sh = os.path.join(ref_env.CKPT_DIR, "model-00003-of-00048.safetensors")
    with safe_open(sh, "pt") as f:
        wsl, ssl = f.get_slice("layers.0.ffn.experts.0.w1.weight"), f.get_slice("layers.0.ffn.experts.0.w1.scale")
        dt_w, dt_s = wsl.get_dtype(), ssl.get_dtype()
        w, s = f.get_tensor("layers.0.ffn.experts.0.w1.weight"), f.get_tensor("layers.0.ffn.experts.0.w1.scale")
    print(f"   dtypes in file: weight={dt_w} {tuple(w.shape)} scale={dt_s} {tuple(s.shape)}")
    assert w.dtype == torch.int8 and s.dtype == torch.float8_e8m0fnu
    out_dim, in_dim = w.shape[0], w.shape[1] * 2
    s_f = s.float()
    # (1) kernel_cpu / model path: bytes viewed as float4_e2m1fn_x2, decode, apply e8m0 scale per 32 along K
    mine = K._fp4_unpack(w.view(torch.float4_e2m1fn_x2)) * s_f.repeat_interleave(32, dim=1)
    # (2) convert.py cast_e2m1fn_to_e4m3fn (the repo's own dequant: e4m3 payload x e8m0 32x32 block scale)
    x8, sb = conv.cast_e2m1fn_to_e4m3fn(w, s)
    via_conv = x8.float().view(out_dim // 32, 32, in_dim // 32, 32) * sb.float()[:, None, :, None]
    via_conv = via_conv.reshape(out_dim, in_dim)
    # (3) convert.py FP4_TABLE nibble decode (low nibble first) x scale
    u = w.view(torch.uint8)
    tab = conv.FP4_TABLE
    tbl = torch.stack([tab[(u & 15).long()], tab[((u >> 4) & 15).long()]], -1).flatten(-2) * s_f.repeat_interleave(32, 1)
    e12, e13 = relL2(mine, via_conv), relL2(mine, tbl)
    rec("C1 real expert0.w1 dequant: kernel_cpu vs convert.cast_e2m1fn_to_e4m3fn", e12, e12 == 0.0, f"max|d|={float((mine - via_conv).abs().max()):.1e}; fp4 value histogram over {mine.numel()} weights; scale exps {int(torch.log2(s_f).min())}..{int(torch.log2(s_f).max())}")
    rec("C2 real expert0.w1 dequant: kernel_cpu vs convert.FP4_TABLE x scale", e13, e13 == 0.0)
    # (4) fp4_gemm on the real weight with a real-shaped bf16 activation
    x = (torch.randn(6, in_dim) * 2).bfloat16()
    xq, xs = K.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    xd = (xq.float().view(6, -1, 32) * xs.float().unsqueeze(-1)).view(6, in_dim)
    ref = t2n(xd) @ t2n(mine).T
    K.EXACT_FP32 = True
    y = K.fp4_gemm(xq, xs, w.view(torch.float4_e2m1fn_x2), s, torch.float8_e8m0fnu, act_block_size=32)
    K.EXACT_FP32 = False
    rec("C3 fp4_gemm on real expert0.w1 (exact mode) vs float64 dequant", relL2(y, ref), relL2(y, ref) <= GATE)
    y = K.fp4_gemm(xq, xs, w.view(torch.float4_e2m1fn_x2), s, torch.float8_e8m0fnu, act_block_size=32)
    rec("C3b same, default bf16 C tile (informational)", relL2(y, ref), relL2(y, ref) < 4e-3)
    # (5) real FP8 block-scaled weight through fp8_gemm: shared_experts.w1 of layer 0
    with safe_open(sh, "pt") as f:
        w8, s8 = f.get_tensor("layers.0.ffn.shared_experts.w1.weight"), f.get_tensor("layers.0.ffn.shared_experts.w1.scale")
    n8, k8 = w8.shape
    wd = (w8.float().view(n8 // 32, 32, k8 // 32, 32) * s8.float()[:, None, :, None]).reshape(n8, k8)
    ref8 = t2n(xd) @ t2n(wd).T
    K.EXACT_FP32 = True
    y8 = K.fp8_gemm(xq, xs, w8, s8, torch.float8_e8m0fnu, block_size=32)
    K.EXACT_FP32 = False
    rec("C4 fp8_gemm on real layers.0 shared_experts.w1 (exact mode) vs float64", relL2(y8, ref8), relL2(y8, ref8) <= GATE)


def main():
    part_a()
    part_b1_rope()
    part_b2_router()
    part_b3_dspark()
    part_c_real_fp4()
    json.dump(RESULTS, open(os.path.join(HERE, "parity_results.json"), "w"), indent=1)
    print("\nRESULT:", "ALL PASS" if not FAILS else f"FAILURES: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
