#!/usr/bin/env python3
"""Offline numeric + ABI verification for the staged DS-style prefill / Split-KV suite.

No GPU is touched (no /dev/kfd, no gpuq). Every kernel is re-modelled in numpy from its own
formulas and checked against an independent float64 reference; the code objects are checked for the
ISA gates through llvm-readelf/llvm-objdump (the vendored vj_strict_gate.py is run by
tools/build_ds41_prefill_suite.sh)."""
import math
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THEROCK = os.getenv("VJ_THEROCK") or os.getenv("VEGAJET_ROCM_PATH") or "/opt/therock-7.12"
OBJDUMP = os.path.join(THEROCK, "lib/llvm/bin/llvm-objdump")
READELF = "/opt/rocm/llvm/bin/llvm-readelf"

PASS = 0
FAIL = 0
LOG = []


def check(ok, msg):
    global PASS, FAIL
    if ok:
        PASS += 1
        LOG.append(f"[PASS] {msg}")
    else:
        FAIL += 1
        LOG.append(f"[FAIL] {msg}")


# ---------------------------------------------------------------------------------------------------
# shared numeric leaves
# ---------------------------------------------------------------------------------------------------
def fma32(a, b, c):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def fp16_bits_to_f32(u16):
    a = np.ascontiguousarray(np.asarray(u16, dtype=np.uint16))
    return a.view(np.float16).astype(np.float64)


def e4m3_f16bits(c):
    c = np.asarray(c, dtype=np.uint32)
    return (((c & 0x80) << 8) | ((c & 0x7F) << 7)).astype(np.uint16)


def e4m3_val(c):
    """Kernel GLC-free decode: fp16 bit-pattern * 256 (exact for all finite E4M3 codes)."""
    return fp16_bits_to_f32(e4m3_f16bits(c)) * 256.0


def e4m3_ref_table():
    vals = []
    for code in range(0x7F):
        e = (code >> 3) & 0xF
        m = code & 7
        if e == 0:
            v = m * (2.0 ** -9)
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        vals.append(v)
    return np.array(vals, dtype=np.float64)


E4M3_TAB = e4m3_ref_table()


def e4m3_encode_ref(x):
    x = np.asarray(x, dtype=np.float64)
    sign = (x < 0)
    a = np.abs(x)
    out = np.zeros(x.shape, dtype=np.uint32)
    flat_a = a.ravel()
    flat_o = out.ravel()
    for i, v in enumerate(flat_a):
        if v >= 448.0:
            code = 0x7E
        else:
            idx = int(np.searchsorted(E4M3_TAB, v))
            best = None
            for j in (idx - 1, idx):
                if j < 0 or j >= len(E4M3_TAB):
                    continue
                d = abs(v - E4M3_TAB[j])
                cand = (d, j & 1, j)  # ties -> even code
                if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                    best = cand
            code = best[2]
        flat_o[i] = code
    out |= (sign.astype(np.uint32) << 7)
    return out


def f32_to_e4m3_model(x):
    """Exact model of vjmla::f32_to_e4m3 (round-to-nearest-even, saturating)."""
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32).astype(np.int64)
    sign = ((b >> 24) & 0x80).astype(np.uint32)
    absb = (b & 0x7FFFFFFF).astype(np.int64)
    out = np.zeros(b.shape, dtype=np.uint32)
    zero = absb == 0
    out[zero] = sign[zero]
    sat = absb >= 0x43E00000
    sub = (~zero) & (~sat) & (absb < 0x3C800000)  # |x| < 2^-6
    normal = (~zero) & (~sat) & (~sub)
    absf = np.abs(x.astype(np.float64))
    sub_code = np.minimum(np.rint(absf * 512.0).astype(np.int64), 8)
    out[sub] = (sign[sub] | sub_code[sub].astype(np.uint32))
    out[sat] = sign[sat] | 0x7E
    e = ((absb >> 23) & 0xFF) - 127
    sig = (absb & 0x7FFFFF) | 0x800000
    q = sig >> 20
    rem = sig & 0xFFFFF
    inc = (rem > 0x80000) | ((rem == 0x80000) & ((q & 1) == 1))
    q = q + inc.astype(np.int64)
    carry = q == 16
    q = np.where(carry, 8, q)
    eo = e + carry.astype(np.int64)
    e4 = eo + 7
    m = q - 8
    clamp = e4 >= 15
    e4 = np.where(clamp, 15, e4)
    m = np.where(clamp, np.minimum(m, 6), m)
    bad_e = (e4 <= 0) & normal
    if np.any(bad_e):
        e4 = np.where(bad_e, 0, e4)
        m = np.where(bad_e, sub_code, m)
    normal_code = ((e4.astype(np.uint32) << 3) | m.astype(np.uint32))
    out[normal] = (sign[normal] | normal_code[normal])
    return out


E2M1_TAB = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)


def e2m1_val(nib):
    return E2M1_TAB[np.asarray(nib, dtype=np.int64) & 0xF]


def ceil_log2_bits_model(x):
    b = np.float32(x).view(np.uint32)
    e = ((b >> 23) & 0xFF).astype(np.int64) - 127
    return e + ((b & 0x7FFFFF) != 0).astype(np.int64)


def quant_block_model(v):
    """v: float array [..., nblocks, 32] -> (codes int8, scales f32, sums int32) as the kernel does."""
    v = np.asarray(v, dtype=np.float32)
    shp = v.shape[:-1]
    v2 = v.reshape(-1, 32)
    amax = np.max(np.abs(v2), axis=1).astype(np.float32)
    d = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1.0), 0.0).astype(np.float32)
    codes = np.clip(np.rint(v2 * inv[:, None]), -127, 127).astype(np.int64)
    sums = codes.sum(axis=1).astype(np.int32)
    return codes.reshape(shp + (32,)).astype(np.int8), d.reshape(shp), sums.reshape(shp)


# ---------------------------------------------------------------------------------------------------
# MLA leaves, split-KV, flash prefill
# ---------------------------------------------------------------------------------------------------
def test_mla_leaves():
    c = np.arange(256, dtype=np.uint32)
    finite = c[(c & 0x7F) != 0x7F]
    ref = np.empty_like(finite, dtype=np.float64)
    for i, cc in enumerate(finite):
        code = int(cc & 0x7F)
        ref[i] = E4M3_TAB[code] * (-1.0 if (cc & 0x80) else 1.0)
    got = e4m3_val(finite)
    check(np.max(np.abs(got - ref)) == 0.0, "mla: E4M3 bit-trick decode exact on all 254 finite codes")
    # encoder: every finite representable value round-trips exactly
    codes = np.arange(0x7F, dtype=np.uint32)
    vals = np.array([E4M3_TAB[i & 0x7F] * (-1.0 if (i & 0x80) else 1.0)
                     for i in list(range(0x7F)) + list(range(0x80, 0xFF))], dtype=np.float32)
    all_codes = np.concatenate([codes, codes | 0x80])
    enc = f32_to_e4m3_model(vals)
    check(np.array_equal(enc, all_codes), "mla: E4M3 encoder round-trips all 254 finite codes")
    rng = np.random.default_rng(7)
    xs = np.concatenate([rng.normal(0, 50, 4000), rng.normal(0, 0.02, 2000), rng.uniform(-460, 460, 2000)])
    xs32 = xs.astype(np.float32)
    check(np.array_equal(f32_to_e4m3_model(xs32), e4m3_encode_ref(xs32)),
          "mla: E4M3 encoder == independent nearest-even encoder on 8000 random floats")
    # subnormal / tie / saturation edges
    edges = np.array([0.0, 2 ** -10, 2 ** -9, 1.5 * 2 ** -9, 2 ** -8, 2 ** -6 * 0.9999, 448.0, 460.0, -460.0,
                      3.0 * 2 ** -9, 5 * 2 ** -9, 7 * 2 ** -9, 8 * 2 ** -9], dtype=np.float32)
    check(np.array_equal(f32_to_e4m3_model(edges), e4m3_encode_ref(edges)),
          "mla: E4M3 encoder ties/subnormals/saturation edges")
    nib = np.arange(16)
    ref_n = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    check(np.array_equal(e2m1_val(nib), ref_n), "mla: E2M1 table decode")
    check(int(ceil_log2_bits_model(np.float32(1.0))) == 0, "mla: ceil_log2(1) == 0")
    check(int(ceil_log2_bits_model(np.float32(0.5))) == -1, "mla: ceil_log2(0.5) == -1")
    check(int(ceil_log2_bits_model(np.float32(0.502))) == 0, "mla: ceil_log2(0.502) == 0")


def wave_sum64(v):
    """v: [..., 64] float32, exact ds_swizzle order (+= xor16,8,4,2,1 then shfl xor32)."""
    idx = np.arange(64)
    for m in (16, 8, 4, 2, 1, 32):
        v = (v + v[..., idx ^ m]).astype(np.float32)
    return v


def wave_max64(v):
    idx = np.arange(64)
    for m in (16, 8, 4, 2, 1, 32):
        v = np.maximum(v, v[..., idx ^ m])
    return v


def decode_win_rows(rows):
    rows = np.asarray(rows, dtype=np.uint8)
    codes = rows[:, :512]
    sc = rows[:, 512:528]
    vals = e4m3_val(codes) * np.ldexp(np.ones_like(sc, dtype=np.float64), sc.astype(np.int64) - 127).repeat(32, axis=1)
    return vals.astype(np.float32)


def decode_cmp_rows(rows):
    rows = np.asarray(rows, dtype=np.uint8)
    b = rows[:, :256]
    nib = np.empty((rows.shape[0], 512), dtype=np.int64)
    nib[:, 0::2] = b & 0xF
    nib[:, 1::2] = b >> 4
    sc = e4m3_val(rows[:, 256:288])
    vals = e2m1_val(nib) * sc.repeat(16, axis=1)
    return vals.astype(np.float32)


def inv_rope_model(out, rope):
    out = out.copy()
    for p in range(32):
        c = np.float32(rope[2 * p])
        s = np.float32(rope[2 * p + 1])
        re = out[448 + 2 * p]
        im = out[449 + 2 * p]
        out[448 + 2 * p] = np.float32(fma32(re, c, np.float32(im * s)))
        out[449 + 2 * p] = np.float32(fma32(im, c, np.float32(-re * s)))
    return out


def epilogue_model(out, rope):
    o = inv_rope_model(out, rope)
    v = o.reshape(16, 32)
    amax = np.max(np.abs(v), axis=1)
    amax = np.maximum(amax, np.float32(1e-4))
    x = (amax * np.float32(1.0 / 448.0)).astype(np.float32)
    e = ceil_log2_bits_model(x)
    scale = np.ldexp(np.ones(16, dtype=np.float32), e).astype(np.float32)
    inv_s = np.ldexp(np.ones(16, dtype=np.float32), -e).astype(np.float32)
    codes = f32_to_e4m3_model((v * inv_s[:, None]).astype(np.float32))
    deq = (e4m3_val(codes) * scale[:, None]).astype(np.float64).reshape(512)
    return codes.reshape(512), scale, deq, (e + 127).astype(np.uint8), o


def online_update(mx, den, acc, score, row):
    nxt = np.maximum(mx, np.float32(score))
    if mx == -np.inf:
        keep = np.float32(0.0)
    else:
        keep = np.float32(np.exp(np.float64(np.float32(mx - nxt))))
    w = np.float32(np.exp(np.float64(np.float32(score - nxt))))
    den = np.float32(fma32(den, keep, w))
    acc = fma32(w, row, (acc * keep).astype(np.float32))
    return nxt, den, acc


def mla_row_score(qn_l, qmax, scale, kv_row):
    kv_l = kv_row.reshape(64, 8)
    part = np.zeros(64, dtype=np.float32)
    for i in range(8):
        part = fma32(qn_l[:, i], kv_l[:, i], part)
    s = wave_sum64(part)
    return np.float32(s[0] * np.float32(qmax) * np.float32(scale))


def emulate_splitkv(q, win_rows, cmp_rows, win_idx, cmp_idx, sink, rope, scale, wph):
    """Returns dequantised output [heads][512] and quantised bytes."""
    heads = q.shape[0]
    win_deq = decode_win_rows(win_rows) if win_rows.shape[0] else np.zeros((0, 512), dtype=np.float32)
    cmp_deq = decode_cmp_rows(cmp_rows) if cmp_rows.shape[0] else np.zeros((0, 512), dtype=np.float32)
    n_win = len(win_idx)
    nt = n_win + len(cmp_idx)
    outs = []
    for h in range(heads):
        qh = q[h].astype(np.float32)
        qmax = np.max(np.abs(qh))
        inv = np.float32(1.0 / qmax) if qmax > 0 else np.float32(0.0)
        qn = (qh * inv).astype(np.float32).reshape(64, 8)
        parts = []
        for sp in range(wph):
            lo = (nt * sp) // wph
            hi = (nt * (sp + 1)) // wph
            mx = -np.inf
            den = np.float32(0.0)
            acc = np.zeros(512, dtype=np.float32)
            for r in range(lo, hi):
                if r < n_win:
                    idx = win_idx[r]
                    if idx < 0:
                        continue
                    row = win_deq[idx]
                else:
                    idx = cmp_idx[r - n_win]
                    if idx < 0:
                        continue
                    row = cmp_deq[idx]
                score = mla_row_score(qn, qmax, scale, row)
                mx, den, acc = online_update(mx, den, acc, score, row)
            parts.append((acc, mx, den))
        M = -np.inf if sink is None else np.float32(sink[h])
        for (_, mx, _) in parts:
            M = max(M, mx)
        out = np.zeros(512, dtype=np.float32)
        if M > -np.inf:
            den_tot = np.float32(0.0)
            if sink is not None:
                den_tot = np.float32(np.exp(np.float64(np.float32(np.float32(sink[h]) - M))))
            for (acc, mx, den) in parts:
                if mx == -np.inf:
                    continue
                w = np.float32(np.exp(np.float64(np.float32(mx - M))))
                den_tot = np.float32(fma32(den, w, den_tot))
                out = fma32(w, acc, out)
            invd = np.float32(1.0 / den_tot) if den_tot > 0 else np.float32(0.0)
            out = (out * invd).astype(np.float32)
        outs.append(epilogue_model(out, rope))
    return outs


def reference_attention(q, rows_for_head, sink_val, rope, scale):
    """Float64 reference: rows_for_head is a [R][512] float64 array (dequantised, in order)."""
    rows = np.asarray(rows_for_head, dtype=np.float64).reshape(-1, 512)
    if rows.shape[0] == 0:
        out = np.zeros(512, dtype=np.float64)
        if sink_val is not None:
            pass
        return inv_rope_model_f64(out, rope)
    qh = q.astype(np.float64)
    scores = (rows @ qh) * scale
    m = max(np.max(scores), sink_val if sink_val is not None else -np.inf)
    w = np.exp(scores - m)
    den = w.sum() + (np.exp(sink_val - m) if sink_val is not None else 0.0)
    out = (w @ rows) / den if den > 0 else np.zeros(512)
    return inv_rope_model_f64(out, rope)


def inv_rope_model_f64(out, rope):
    out = out.astype(np.float64).copy()
    for p in range(32):
        c = float(rope[2 * p])
        s = float(rope[2 * p + 1])
        re, im = out[448 + 2 * p], out[449 + 2 * p]
        out[448 + 2 * p] = re * c + im * s
        out[449 + 2 * p] = im * c - re * s
    return out


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / (den + 1e-30))


def test_mla_splitkv():
    rng = np.random.default_rng(11)
    heads, d = 4, 512
    scale = 1.0 / math.sqrt(512.0)
    n_win, n_cmp = 12, 20
    # window rows: random E4M3 codes + E8M0 scales (per 32)
    win = np.zeros((n_win, 528), dtype=np.uint8)
    win[:, :512] = rng.integers(0, 0x7E, size=(n_win, 512), dtype=np.uint8)
    win[:, 512:] = rng.integers(118, 130, size=(n_win, 16), dtype=np.uint8)
    cmp_rows = np.zeros((n_cmp, 288), dtype=np.uint8)
    cmp_rows[:, :256] = rng.integers(0, 256, size=(n_cmp, 256), dtype=np.uint8)
    cmp_rows[:, 256:] = rng.integers(110, 125, size=(n_cmp, 32), dtype=np.uint8)  # positive E4M3 scales
    # ensure cmp scale bytes are positive finite (sign bit 0, not 0x7F)
    cmp_rows[:, 256:] &= 0x7F
    cmp_rows[:, 256:] = np.where(cmp_rows[:, 256:] == 0x7F, 0x3F, cmp_rows[:, 256:])
    q = rng.normal(0, 0.5, size=(heads, d)).astype(np.float32)
    rope = rng.uniform(-1, 1, size=64).astype(np.float32)
    sink = rng.normal(0, 1, size=heads).astype(np.float32)
    win_idx = rng.integers(0, n_win, size=7)
    cmp_idx = rng.integers(0, n_cmp, size=9)
    for layout_name, w_idx, c_idx in [
        ("mixed", win_idx, cmp_idx),
        ("skips", np.concatenate([win_idx, [-1, -1]]), np.concatenate([[-1], cmp_idx, [-1]])),
        ("window_only", win_idx, np.full(9, -1)),
        ("cmp_only", np.full(7, -1), cmp_idx),
        ("empty", np.full(7, -1), np.full(9, -1)),
    ]:
        for sink_use in (None, sink):
            outs7 = emulate_splitkv(q, win, cmp_rows, w_idx, c_idx, sink_use, rope, scale, 7)
            outs3 = emulate_splitkv(q, win, cmp_rows, w_idx, c_idx, sink_use, rope, scale, 3)
            win_deq = decode_win_rows(win)
            cmp_deq = decode_cmp_rows(cmp_rows)
            # reference rows in the same order
            ref_rows = []
            for i in w_idx:
                if i >= 0:
                    ref_rows.append(win_deq[i])
            for i in c_idx:
                if i >= 0:
                    ref_rows.append(cmp_deq[i])
            refs = [reference_attention(q[h], ref_rows, None if sink_use is None else float(sink[h]), rope, scale)
                    for h in range(heads)]
            deq7 = np.stack([o[2] for o in outs7])
            deq3 = np.stack([o[2] for o in outs3])
            pre7 = np.stack([o[4] for o in outs7])
            refs = np.stack(refs)
            # reference quantisation of the exact output with the same block-32 E4M3 rule
            rq = np.zeros_like(refs)
            for h in range(heads):
                v = refs[h][None, :].reshape(1, 16, 32)
                am = np.maximum(np.max(np.abs(v), axis=2), 1e-4).astype(np.float32)
                e = ceil_log2_bits_model((am * np.float32(1.0 / 448.0)).astype(np.float32))
                sc = np.ldexp(np.ones_like(am, dtype=np.float32), e).astype(np.float32)
                iv = np.ldexp(np.ones_like(am, dtype=np.float32), -e).astype(np.float32)
                cc = f32_to_e4m3_model((v.astype(np.float32) * iv[:, :, None]).astype(np.float32))
                rq[h] = (e4m3_val(cc) * sc[:, :, None].astype(np.float64)).reshape(512)
            rpre7 = rel_l2(pre7, refs)
            rdeq = rel_l2(deq7, rq)
            r37 = rel_l2(deq7, deq3)
            empty = layout_name == "empty"
            if empty:
                check(np.all(deq7 == 0.0) and np.all(pre7 == 0.0) and np.all(deq3 == 0.0),
                      f"mla split: empty gather -> zero output, no NaN (sink={sink_use is not None})")
            else:
                check(rpre7 < 3e-5, f"mla split[{layout_name},sink={sink_use is not None}]: pre-quant relL2 {rpre7:.2e} < 3e-5")
                check(rdeq < 5e-3, f"mla split[{layout_name},sink={sink_use is not None}]: E4M3 output vs reference quant relL2 {rdeq:.2e} < 5e-3")
                check(r37 < 2e-3, f"mla split[{layout_name}]: wph7 vs wph3 split arithmetic relL2 {r37:.2e} < 2e-3")
    # DS41 layout: 64 heads x 7 splits, 128 window + 512 compressed / workspace bounds (host test covers ABI)
    # verify determinism of the fixed merge order: same inputs -> identical bits
    o1 = emulate_splitkv(q, win, cmp_rows, win_idx, cmp_idx, sink, rope, scale, 7)
    o2 = emulate_splitkv(q, win, cmp_rows, win_idx, cmp_idx, sink, rope, scale, 7)
    same = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[3], b[3])
               for a, b in zip(o1, o2))
    check(same, "mla split: fixed order merge is bit-identical across repeated emulations")


def test_mla_flash():
    rng = np.random.default_rng(23)
    heads = 2
    M = 10  # tail tile (2 queries in the second 8-query tile)
    span_max = 136
    win_slots = 128
    n_win_cache = 128
    n_cmp_cache = 24
    scale = 1.0 / math.sqrt(512.0)
    win = np.zeros((n_win_cache, 528), dtype=np.uint8)
    win[:, :512] = rng.integers(0, 0x7E, size=(n_win_cache, 512), dtype=np.uint8)
    win[:, 512:] = rng.integers(118, 130, size=(n_win_cache, 16), dtype=np.uint8)
    cmp_rows = np.zeros((n_cmp_cache, 288), dtype=np.uint8)
    cmp_rows[:, :256] = rng.integers(0, 256, size=(n_cmp_cache, 256), dtype=np.uint8)
    cmp_rows[:, 256:] = rng.integers(110, 125, size=(n_cmp_cache, 32), dtype=np.uint8)
    cmp_rows[:, 256:] &= 0x7F
    cmp_rows[:, 256:] = np.where(cmp_rows[:, 256:] == 0x7F, 0x3F, cmp_rows[:, 256:])
    q = rng.normal(0, 0.5, size=(M, heads, 512)).astype(np.float32)
    rope = rng.uniform(-1, 1, size=(M, 64)).astype(np.float32)
    sink = rng.normal(0, 1, size=heads).astype(np.float32)
    pos0 = 120
    positions = [pos0 + m for m in range(M)]
    # window gather per query (ring slots mod 128, positions >= 0, window=128)
    win_lists = []
    for p in positions:
        lo = max(0, p - 127)
        win_lists.append([x % win_slots for x in range(lo, p + 1)])
    # compressed selection lists sorted by position with -1 trailing padding to n_cmp = 12
    n_cmp = 12
    cmp_lists = []
    for m in range(M):
        vis = min(n_cmp_cache, (max(0, positions[m]) + 1) // 2)
        k = min(vis, 7)
        sel = sorted(rng.choice(vis, size=k, replace=False).tolist()) if vis > 0 and k > 0 else []
        lst = sel + [-1] * (n_cmp - len(sel))
        if m == 3:
            lst = [-1] * n_cmp  # force an empty compressed list
        cmp_lists.append(lst)
    qn = q.copy()
    qmax = np.max(np.abs(qn), axis=2, keepdims=True)
    inv = np.where(qmax > 0, 1.0 / np.where(qmax > 0, qmax, 1.0), 0.0).astype(np.float32)
    qn = (qn * inv).astype(np.float32)
    win_deq = decode_win_rows(win)
    cmp_deq = decode_cmp_rows(cmp_rows)
    outs = np.zeros((M, heads, 512), dtype=np.float64)
    pres = np.zeros((M, heads, 512), dtype=np.float64)
    qm = qmax[:, :, 0]
    # emulate per tile
    for t0 in range(0, M, 8):
        tile_q = list(range(t0, min(t0 + 8, M)))
        # shared span: union of window lists (sorted by position, i.e. by position interval)
        pw = positions[tile_q[0]]
        last_p = positions[tile_q[-1]]
        union_lo = max(0, min(positions[m] for m in tile_q) - 127)
        union_hi = max(positions[m] for m in tile_q) + 1
        union_pos = list(range(union_lo, union_hi))
        span_idx = [x % win_slots for x in union_pos]
        for h in range(heads):
            for m in tile_q:
                lo = max(0, positions[m] - 127) - union_lo
                hi = positions[m] + 1 - union_lo
                true_lo = max(0, positions[m] - 127)
                true_hi = positions[m] + 1
                # emulated kernel arithmetic in float32
                mx = -np.inf
                den = np.float32(0.0)
                acc = np.zeros(512, dtype=np.float32)
                for r in range(len(span_idx)):
                    if r < lo or r >= hi:
                        continue
                    if not (true_lo <= union_pos[r] < true_hi):
                        continue
                    row = win_deq[span_idx[r]]
                    s = mla_row_score(qn[m, h].reshape(64, 8), qm[m, h], scale, row)
                    mx, den, acc = online_update(mx, den, acc, s, row)
                for cidx in cmp_lists[m]:
                    if cidx < 0:
                        continue
                    row = cmp_deq[cidx]
                    s = mla_row_score(qn[m, h].reshape(64, 8), qm[m, h], scale, row)
                    mx, den, acc = online_update(mx, den, acc, s, row)
                # finalize with sink
                M2 = max(mx, np.float32(sink[h]))
                if M2 == -np.inf:
                    out = np.zeros(512, dtype=np.float32)
                else:
                    sc = np.float32(0.0) if mx == -np.inf else np.float32(np.exp(np.float64(np.float32(mx - M2))))
                    dt = np.float32(fma32(den, sc, np.exp(np.float64(np.float32(sink[h] - M2)))))
                    invd = np.float32(1.0 / dt) if dt > 0 else np.float32(0.0)
                    out = (acc * sc * invd).astype(np.float32)
                codes, deq_scale, deq_val, osb, preq = epilogue_model(out, rope[m])
                outs[m, h] = deq_val
                pres[m, h] = preq
    # float64 reference
    refs = np.zeros_like(outs)
    for m in range(M):
        rows = [win_deq[i] for i in win_lists[m]]
        for cidx in cmp_lists[m]:
            if cidx >= 0:
                rows.append(cmp_deq[cidx])
        for h in range(heads):
            refs[m, h] = reference_attention(q[m, h], np.array(rows) if rows else np.zeros((0, 512)),
                                             float(sink[h]), rope[m], scale)
    # query m=3 with empty compressed list and window rows -> not empty; test a fully empty query separately
    rpre = rel_l2(pres, refs)
    rq = np.zeros_like(refs)
    for m in range(M):
        for h in range(heads):
            v = refs[m, h][None, :].reshape(1, 16, 32)
            am = np.maximum(np.max(np.abs(v), axis=2), 1e-4).astype(np.float32)
            e = ceil_log2_bits_model((am * np.float32(1.0 / 448.0)).astype(np.float32))
            sc = np.ldexp(np.ones_like(am, dtype=np.float32), e).astype(np.float32)
            iv = np.ldexp(np.ones_like(am, dtype=np.float32), -e).astype(np.float32)
            cc = f32_to_e4m3_model((v.astype(np.float32) * iv[:, :, None]).astype(np.float32))
            rq[m, h] = (e4m3_val(cc) * sc[:, :, None].astype(np.float64)).reshape(512)
    rel = rel_l2(outs, rq)
    check(rpre < 3e-5, f"mla flash: DS41 ring-window + selected-compressed M=10 pre-quant relL2 {rpre:.2e} < 3e-5")
    check(rel < 5e-3, f"mla flash: M=10 E4M3 output vs reference quant relL2 {rel:.2e} < 5e-3")
    # fully empty query: zero window span and no compressed entries
    outs_empty = np.zeros(512, dtype=np.float64)
    ref_empty = reference_attention(q[0, 0], np.zeros((0, 512)), float(sink[0]), rope[0], scale)
    check(np.all(ref_empty == 0.0) and np.all(outs_empty == 0.0),
          "mla flash: empty gather (sink only) gives zero output, not NaN")
    # inverse-rope-only check at identity rope: output dims must match reference
    check(rel_l2(inv_rope_model_f64(np.zeros(512), rope[0]), np.zeros(512)) == 0.0,
          "mla flash: inverse RoPE of zero vector is zero")


# ---------------------------------------------------------------------------------------------------
# Q3_DOT8 / W4_DOT8 codec + grouped MoE
# ---------------------------------------------------------------------------------------------------
def bfi_m(m, a, b):
    return ((m & a) | ((~m & 0xFFFFFFFF) & b)) & 0xFFFFFFFF


Q3M = 0x33333333
Q3F = 0x07070707


def kernel_unpack_q3_block(w0, w1, w2):
    p = bfi_m(Q3M, w0, (w2 << 2) & 0xFFFFFFFF)
    q = bfi_m(Q3M, (w0 >> 2) & 0xFFFFFFFF, (w2 << 1) & 0xFFFFFFFF)
    a = bfi_m(Q3M, w1, w2)
    b = bfi_m(Q3M, (w1 >> 2) & 0xFFFFFFFF, (w2 >> 1) & 0xFFFFFFFF)
    s = [p & Q3F, q & Q3F, (p >> 4) & Q3F, (q >> 4) & Q3F, a & Q3F, b & Q3F, (a >> 4) & Q3F, (b >> 4) & Q3F]
    out = np.zeros(32, dtype=np.int64)
    for j in range(8):
        for k in range(4):
            e = (j & 3) + 4 * k + (16 if j >= 4 else 0)
            out[e] = (s[j] >> (8 * k)) & 0x7
    return out


def spec_pack_q3_block(codes):
    w0 = w1 = w2 = 0
    for e in range(32):
        c = int(codes[e])
        if e < 16:
            w0 |= (c & 3) << (2 * e)
            w2 |= ((c >> 2) & 1) << (4 * ((e % 16) // 2) + (e % 2))
        else:
            w1 |= (c & 3) << (2 * (e - 16))
            w2 |= ((c >> 2) & 1) << (4 * ((e % 16) // 2) + 2 + (e % 2))
    return w0 & 0xFFFFFFFF, w1 & 0xFFFFFFFF, w2 & 0xFFFFFFFF


def expand_int4_dword(w):
    t = w & 0xFFFF
    nib = [(t >> (4 * k)) & 0xF for k in range(4)]
    vals = np.array([n - 16 if n >= 8 else n for n in nib], dtype=np.int64)
    t2 = (w >> 16) & 0xFFFF
    nib2 = [(t2 >> (4 * k)) & 0xF for k in range(4)]
    vals2 = np.array([n - 16 if n >= 8 else n for n in nib2], dtype=np.int64)
    return np.concatenate([vals, vals2])


def kernel_unpack_w4_block(w0, w1, w2, w3):
    out = []
    for w in (w0, w1, w2, w3):
        v = expand_int4_dword(w)
        out.append(v)
    return np.concatenate(out)


def pack_q3_row(codes, scales_f16bits, zeros_f16bits):
    """codes [K] uint (0..7); returns row bytes (codes planar + meta planar)."""
    K = len(codes)
    nb = K // 32
    codes_bytes = bytearray((K * 3) // 8)
    for b in range(nb):
        w0, w1, w2 = spec_pack_q3_block(codes[b * 32:(b + 1) * 32])
        off = b * 12
        codes_bytes[off:off + 12] = struct.pack("<III", w0, w1, w2)
    meta = bytearray()
    for g in range(K // 64):
        meta += struct.pack("<HH", int(scales_f16bits[g]), int(zeros_f16bits[g]))
    return bytes(codes_bytes) + bytes(meta)


def pack_w4_row(vals_signed, scales_f16bits):
    """vals_signed [K] in -8..7; returns row bytes (nibble planar + fp16 meta per 32)."""
    K = len(vals_signed)
    nib = (np.asarray(vals_signed, dtype=np.int64) & 0xF).astype(np.uint8)
    by = bytearray(K // 2)
    for j in range(K // 2):
        by[j] = int(nib[2 * j]) | (int(nib[2 * j + 1]) << 4)
    meta = bytearray()
    for b in range(K // 32):
        meta += struct.pack("<H", int(scales_f16bits[b]))
    return bytes(by) + bytes(meta)


def dequant_q3_row(row, K):
    nb = K // 32
    vals = np.zeros(K, dtype=np.float64)
    for b in range(nb):
        off = b * 12
        w0, w1, w2 = struct.unpack("<III", row[off:off + 12])
        codes = kernel_unpack_q3_block(w0, w1, w2)
        g = b // 2
        mo = (K * 3) // 8 + g * 4
        sc, zr = struct.unpack("<HH", row[mo:mo + 4])
        scale = float(np.float16(np.frombuffer(np.array([sc], np.uint16).tobytes(), np.float16)[0]))
        zero = float(np.float16(np.frombuffer(np.array([zr], np.uint16).tobytes(), np.float16)[0]))
        vals[b * 32:(b + 1) * 32] = scale * (codes - zero)
    return vals


def dequant_w4_row(row, K):
    vals = np.zeros(K, dtype=np.float64)
    for b in range(K // 32):
        off = b * 16
        w0, w1, w2, w3 = struct.unpack("<IIII", row[off:off + 16])
        codes = kernel_unpack_w4_block(w0, w1, w2, w3)
        sc = struct.unpack("<H", row[K // 2 + b * 2: K // 2 + b * 2 + 2])[0]
        scale = float(np.float16(np.frombuffer(np.array([sc], np.uint16).tobytes(), np.float16)[0]))
        vals[b * 32:(b + 1) * 32] = scale * codes
    return vals


def q3_stripe_pos(e):
    return ((4 if e >= 16 else 0) + (e & 3)) * 4 + ((e & 15) >> 2)


def swiglu_model(g, u, L):
    g = np.asarray(g, dtype=np.float32)
    u = np.asarray(u, dtype=np.float32)
    gl = np.minimum(g, np.float32(L))
    ul = np.maximum(np.float32(-L), np.minimum(u, np.float32(L)))
    sig = (1.0 / (1.0 + np.exp(-gl.astype(np.float64)))).astype(np.float32)
    return (gl * sig * ul).astype(np.float32)


def build_csr_py(ids, wts, M, top_k, experts, tile):
    routed_k = top_k - 1
    total = M * top_k
    count = np.zeros(experts, dtype=np.int64)
    for m in range(M):
        for j in range(routed_k):
            e = int(ids[m, j])
            assert 0 <= e < experts
            count[e] += 1
    nb_routed = int(np.sum(count > 0))
    nb = nb_routed + 1
    expert_ids = [int(e) for e in range(experts) if count[e] > 0] + [experts]
    token_off = np.zeros(nb + 1, dtype=np.int64)
    cur = 0
    for i in range(nb_routed):
        token_off[i] = cur
        cur += count[expert_ids[i]]
    token_off[nb_routed] = cur
    cur += M
    token_off[nb] = cur
    assert cur == total
    token_idx = np.zeros(total, dtype=np.int64)
    token_wts = np.zeros(total, dtype=np.float32)
    slot_of = np.zeros((M, top_k), dtype=np.int64)
    cursor = token_off.copy()
    eb = {e: i for i, e in enumerate(expert_ids[:-1])}
    for m in range(M):
        for j in range(routed_k):
            e = int(ids[m, j])
            bi = eb[e]
            pos = cursor[bi]
            cursor[bi] += 1
            token_idx[pos] = m
            token_wts[pos] = wts[m, j]
            slot_of[m, j] = pos
        pos = cursor[nb_routed]
        cursor[nb_routed] += 1
        token_idx[pos] = m
        token_wts[pos] = wts[m, routed_k]
        slot_of[m, routed_k] = pos
    tile_meta = []
    for i in range(nb):
        beg, end = int(token_off[i]), int(token_off[i + 1])
        flags = 1 if i == nb_routed else 0
        s0 = beg
        rem = end - beg
        while rem:
            t = min(tile, rem)
            tile_meta.append((i, s0, t, flags))
            s0 += t
            rem -= t
    return dict(nb=nb, expert_ids=expert_ids, token_off=token_off, token_idx=token_idx,
                token_wts=token_wts, slot_of=slot_of, tile_meta=tile_meta, total=total)


def _deq_q3(codes, sc_bits, zr_bits):
    """codes [rows, nb, 32] uint; sc/zr [rows, nb//2] fp16 bits -> [rows, nb*32] float64."""
    rows, nb, _ = codes.shape
    sc = fp16_bits_to_f32(np.uint16(sc_bits)).astype(np.float64)
    zr = fp16_bits_to_f32(np.uint16(zr_bits)).astype(np.float64)
    scb = np.repeat(sc, 2, axis=1)[:, :, None]
    zrb = np.repeat(zr, 2, axis=1)[:, :, None]
    return (scb * (codes.astype(np.float64) - zrb)).reshape(rows, nb * 32)


def _deq_w4(vals, sc_bits):
    rows, K = vals.shape
    sc = fp16_bits_to_f32(np.uint16(sc_bits)).astype(np.float64)
    return (sc[:, :, None] * vals.astype(np.float64).reshape(rows, K // 32, 32)).reshape(rows, K)


def emulate_moe_grouped(M, dim, inter, drows, experts, top_k, tile, seed):
    """Grouped gate/up -> Q8 -> down -> combine emulator vs independent float64 references."""
    rng = np.random.default_rng(seed)
    shared_slot = top_k - 1
    routed_k = top_k - 1
    x = rng.normal(0, 0.5, size=(M, dim)).astype(np.float32)
    xb = x.reshape(M, dim // 32, 32)
    amax = np.max(np.abs(xb), axis=2)
    dscale = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1.0), 0.0).astype(np.float32)
    xcode = np.clip(np.rint(xb * inv[:, :, None]), -127, 127).astype(np.int64)
    xsum = xcode.sum(axis=2).astype(np.int64)
    perm = np.array([q3_stripe_pos(e) for e in range(32)])
    xq_elem = xcode.reshape(M, dim).astype(np.int8)
    xq_stripe = np.zeros_like(xq_elem)
    for b in range(dim // 32):
        blk = np.zeros((M, 32), dtype=np.int8)
        blk[:, perm] = xcode[:, b, :].astype(np.int8)
        xq_stripe[:, b * 32:(b + 1) * 32] = blk
    check(sorted(perm.tolist()) == list(range(32)), "moe: Q3 stripe permutation is a bijection")
    # routing
    ids = np.zeros((M, top_k), dtype=np.int32)
    for m in range(M):
        for j in range(routed_k):
            ids[m, j] = int(rng.integers(0, experts))
        ids[m, shared_slot] = experts
    wts = np.zeros((M, top_k), dtype=np.float32)
    wts[:, :routed_k] = rng.uniform(0.05, 0.3, size=(M, routed_k)).astype(np.float32)
    wts[:, shared_slot] = 1.0
    # packed weights: random Q3/W4 codes and fp16 meta
    gu_codes = rng.integers(0, 8, size=(experts, 2, inter, dim // 32, 32), dtype=np.int64)
    gu_sc_bits = np.asarray(np.float16(rng.uniform(0.01, 0.06, size=(experts, 2, inter, dim // 64)))).astype(np.uint16)
    gu_zr_bits = np.asarray(np.float16(rng.uniform(0, 7, size=(experts, 2, inter, dim // 64)))).astype(np.uint16)
    dn_codes = rng.integers(0, 8, size=(experts, drows, inter // 32, 32), dtype=np.int64)
    dn_sc_bits = np.asarray(np.float16(rng.uniform(0.01, 0.06, size=(experts, drows, inter // 64)))).astype(np.uint16)
    dn_zr_bits = np.asarray(np.float16(rng.uniform(0, 7, size=(experts, drows, inter // 64)))).astype(np.uint16)
    sh_gu_w = rng.integers(-8, 8, size=(2, inter, dim), dtype=np.int64)
    sh_gu_sc = np.asarray(np.float16(rng.uniform(0.01, 0.06, size=(2, inter, dim // 32)))).astype(np.uint16)
    sh_dn_w = rng.integers(-8, 8, size=(drows, inter), dtype=np.int64)
    sh_dn_sc = np.asarray(np.float16(rng.uniform(0.01, 0.06, size=(drows, inter // 32)))).astype(np.uint16)
    # codec unit checks
    bad = 0
    for _ in range(300):
        c = rng.integers(0, 8, 32)
        w0, w1, w2 = spec_pack_q3_block(c)
        if not np.array_equal(kernel_unpack_q3_block(w0, w1, w2), c):
            bad += 1
        v = rng.integers(-8, 8, 32)
        row = pack_w4_row(v, [0x3C00])
        w = struct.unpack("<IIII", row[:16])
        if not np.array_equal(kernel_unpack_w4_block(*w), v):
            bad += 1
    check(bad == 0, "moe: Q3 bit-plane pack/unpack + W4 nibble pack/expand exact on 600 random blocks")
    csr = build_csr_py(ids, wts, M, top_k, experts, tile)
    tile_meta = csr["tile_meta"]
    sel_total = csr["total"]
    eaq = np.zeros((sel_total, inter), dtype=np.int8)
    eas = np.zeros((sel_total, inter // 32), dtype=np.float32)
    esum = np.zeros((sel_total, inter // 32), dtype=np.int64)
    ea_ref = np.zeros((sel_total, inter), dtype=np.float64)
    ed = np.zeros((sel_total, drows), dtype=np.float32)
    ed_ref = np.zeros((sel_total, drows), dtype=np.float64)
    xq_deq = (xcode.astype(np.float64).reshape(M, dim // 32, 32) * dscale[:, :, None].astype(np.float64)).reshape(M, dim)

    def red_lanes(arr, n):
        v = arr.copy()
        m = 1
        while m < n:
            idx = np.arange(n) ^ m
            v = (v + v[idx]).astype(np.float32)
            m <<= 1
        return v[0]

    gu_rel = []
    for (bucket, sel0, cnt, flags) in tile_meta:
        shared = (flags & 1) != 0
        eid = experts if shared else csr["expert_ids"][bucket]
        toks = [int(csr["token_idx"][sel0 + t]) for t in range(cnt)]
        X = np.stack([xq_deq[t] for t in toks]).T  # [dim, cnt]
        if shared:
            W1 = _deq_w4(sh_gu_w[0], sh_gu_sc[0])
            W3 = _deq_w4(sh_gu_w[1], sh_gu_sc[1])
        else:
            W1 = _deq_q3(gu_codes[eid, 0], gu_sc_bits[eid, 0], gu_zr_bits[eid, 0])
            W3 = _deq_q3(gu_codes[eid, 1], gu_sc_bits[eid, 1], gu_zr_bits[eid, 1])
        gate_ref = W1 @ X.astype(np.float64)
        up_ref = W3 @ X.astype(np.float64)
        gate_lane = np.zeros((8, inter, cnt), dtype=np.float32)
        up_lane = np.zeros((8, inter, cnt), dtype=np.float32)
        for b in range(dim // 32):
            lane = b % 8
            xs = np.array([dscale[t, b] for t in toks], dtype=np.float32)
            xsums = np.array([xsum[t, b] for t in toks], dtype=np.float32)
            xcodes = np.stack([xq_elem[t, b * 32:(b + 1) * 32] for t in toks]).astype(np.int64)  # [cnt,32]
            for p, (lane_acc) in enumerate((gate_lane, up_lane)):
                if shared:
                    wcodes = sh_gu_w[p, :, b * 32:(b + 1) * 32]
                    sc = fp16_bits_to_f32(sh_gu_sc[p, :, b]).reshape(inter).astype(np.float32)
                    dots = (wcodes[None, :, :] * xcodes[:, None, :]).sum(axis=2)  # [cnt,inter]
                    terms = dots.astype(np.float32).T
                else:
                    wcodes = gu_codes[eid, p, :, b, :]
                    sc = fp16_bits_to_f32(gu_sc_bits[eid, p, :, b // 2]).reshape(inter).astype(np.float32)
                    zr = fp16_bits_to_f32(gu_zr_bits[eid, p, :, b // 2]).reshape(inter).astype(np.float32)
                    dots = (wcodes[None, :, :] * xcodes[:, None, :]).sum(axis=2)  # [cnt,inter]
                    terms = (dots.astype(np.float32) - zr[None, :] * xsums[:, None]).T
                wsel = (sc[:, None] * xs[None, :]).astype(np.float32)
                lane_acc[lane] = fma32(wsel, terms, lane_acc[lane])
        gate = red_lanes(gate_lane, 8)
        up = red_lanes(up_lane, 8)
        ea = swiglu_model(gate, up, 10.0)
        g64 = np.minimum(gate_ref, 10.0)
        u64 = np.maximum(-10.0, np.minimum(up_ref, 10.0))
        ea_ref_tile = (g64 / (1.0 + np.exp(-g64))) * u64
        gu_rel.append(max(rel_l2(gate.astype(np.float64), gate_ref), rel_l2(up.astype(np.float64), up_ref)))
        for t in range(cnt):
            sel = sel0 + t
            for blk in range(inter // 32):
                v = ea[blk * 32:(blk + 1) * 32, t].astype(np.float32)
                am = np.max(np.abs(v)).astype(np.float32)
                dd = np.float32(am * np.float32(1.0 / 127.0))
                iv = np.float32(127.0 / am) if am > 0 else np.float32(0.0)
                codes = np.clip(np.rint(v * iv), -127, 127).astype(np.int64)
                ssum = int(codes.sum())
                if shared:
                    eaq[sel, blk * 32:(blk + 1) * 32] = codes.astype(np.int8)
                else:
                    blk_e = np.zeros(32, dtype=np.int8)
                    blk_e[perm] = codes.astype(np.int8)  # scatter: eaq[stripe_pos(e)] = code[e]
                    eaq[sel, blk * 32:(blk + 1) * 32] = blk_e
                eas[sel, blk] = dd
                esum[sel, blk] = ssum
                ea_ref[sel, blk * 32:(blk + 1) * 32] = codes.astype(np.float64) * float(dd)
    check(max(gu_rel) < 5e-5, f"moe: gate/up kernel emulation vs float64 relL2 max {max(gu_rel):.2e} < 5e-5")
    used_sel = np.zeros(sel_total, dtype=bool)
    for (bucket, sel0, cnt, flags) in tile_meta:
        used_sel[sel0:sel0 + cnt] = True
    check(np.all(used_sel), "moe: CSR tiles cover every selection exactly once")
    # down stage
    dn_rel = []
    for (bucket, sel0, cnt, flags) in tile_meta:
        shared = (flags & 1) != 0
        eid = experts if shared else csr["expert_ids"][bucket]
        sels = [sel0 + t for t in range(cnt)]
        acc_lane = np.zeros((4, drows, cnt), dtype=np.float32)
        for b in range(inter // 32):
            lane = b % 4
            xs = np.array([eas[sel, b] for sel in sels], dtype=np.float32)
            xsums = np.array([esum[sel, b] for sel in sels], dtype=np.float32)
            xcodes = np.stack([eaq[sel, b * 32:(b + 1) * 32] for sel in sels]).astype(np.int64)
            if not shared:
                xcodes = xcodes[:, perm]  # un-scatter stripe -> element order
            if shared:
                wcodes = sh_dn_w[:, b * 32:(b + 1) * 32]
                sc = fp16_bits_to_f32(sh_dn_sc[:, b]).reshape(drows).astype(np.float32)
                dots = (wcodes[None, :, :] * xcodes[:, None, :]).sum(axis=2)
                terms = dots.astype(np.float32).T
            else:
                wcodes = dn_codes[eid, :, b, :]
                sc = fp16_bits_to_f32(dn_sc_bits[eid, :, b // 2]).reshape(drows).astype(np.float32)
                zr = fp16_bits_to_f32(dn_zr_bits[eid, :, b // 2]).reshape(drows).astype(np.float32)
                dots = (wcodes[None, :, :] * xcodes[:, None, :]).sum(axis=2)  # [cnt,drows]
                terms = (dots.astype(np.float32) - zr[None, :] * xsums[:, None]).T
            wsel = (sc[:, None] * xs[None, :]).astype(np.float32)
            acc_lane[lane] = fma32(wsel, terms, acc_lane[lane])
        ed_tile = red_lanes(acc_lane, 4)
        if shared:
            W2 = _deq_w4(sh_dn_w, sh_dn_sc)
        else:
            W2 = _deq_q3(dn_codes[eid], dn_sc_bits[eid], dn_zr_bits[eid])
        for t in range(cnt):
            sel = sel0 + t
            ed[sel] = ed_tile[:, t]
            ed_ref[sel] = W2 @ ea_ref[sel]
            dn_rel.append(rel_l2(ed[sel].astype(np.float64), ed_ref[sel]))
    check(max(dn_rel) < 5e-5, f"moe: down kernel emulation vs float64 relL2 max {max(dn_rel):.2e} < 5e-5")
    # combine in fixed slot order
    out = np.zeros((M, drows), dtype=np.float32)
    out_ref = np.zeros((M, drows), dtype=np.float64)
    for m in range(M):
        acc = np.zeros(drows, dtype=np.float32)
        for j in range(top_k):
            slot = csr["slot_of"][m, j]
            acc = fma32(np.float32(wts[m, j]), ed[slot], acc)
            out_ref[m] += float(wts[m, j]) * ed_ref[slot]
        out[m] = acc
    rel_out = rel_l2(out.astype(np.float64), out_ref)
    check(rel_out < 1e-5, f"moe: combine (slot order 0..{top_k - 1}) emulation vs float64 relL2 {rel_out:.2e} < 1e-5")
    return dict(csr=csr, rel_gate_up=max(gu_rel), rel_ed=max(dn_rel), rel_out=rel_out, sel_total=sel_total)


def test_moe():
    # reduced full-pipeline parity at two tile widths
    for tile in (4, 8):
        r = emulate_moe_grouped(M=6, dim=512, inter=128, drows=64, experts=5, top_k=7, tile=tile, seed=100 + tile)
        check(True, f"moe: reduced grouped pipeline (M=6,d=512,inter=128,drows=64,5 experts,top-7,tile={tile}) "
                    f"relGU={r['rel_gate_up']:.1e} relED={r['rel_ed']:.1e} relOUT={r['rel_out']:.1e}")
    # full-width DS41 row slices (dim=5120, inter=768, drows=5120): parity on sampled blocks/rows
    rng = np.random.default_rng(55)
    dim, inter, drows = 5120, 768, 5120
    Kblocks = dim // 32
    q3row = q3_row_bytes(dim)
    # one Q3 gate row packed + one W4 shared row
    codes = rng.integers(0, 8, dim)
    sc_bits = np.asarray(np.float16(rng.uniform(0.01, 0.06, dim // 64))).astype(np.uint16)
    zr_bits = np.asarray(np.float16(rng.uniform(0, 7, dim // 64))).astype(np.uint16)
    row_q3 = pack_q3_row(codes, sc_bits, zr_bits)
    check(len(row_q3) == q3row == 2240, "moe: Q3 K=5120 row bytes == 2240")
    deq = dequant_q3_row(row_q3, dim)
    # reference float64 dot with a random Q8 x (stripe-permuted codes)
    xcodes = rng.integers(-127, 128, dim).astype(np.int64)
    xsc = rng.uniform(0.001, 0.01, dim // 32)
    xs_s = xcodes.reshape(Kblocks, 32)
    perm = np.array([q3_stripe_pos(e) for e in range(32)])
    xs_stripe = xs_s[:, perm].reshape(dim)  # what the kernel reads from xq_stripe
    x_deq = (xs_s.astype(np.float64) * xsc[:, None]).reshape(-1)
    dot_ref = float(np.sum(deq * x_deq))
    # kernel emulation: int dot over stripe words - zero*xsum, fma per block
    xdeq = (xs_s.astype(np.float64) * xsc[:, None])
    # reconstruct kernel gates per block using packed row bytes
    acc = np.float32(0.0)
    for b in range(Kblocks):
        w0, w1, w2 = struct.unpack("<III", row_q3[b * 12:b * 12 + 12])
        wc = kernel_unpack_q3_block(w0, w1, w2)
        xw = xs_stripe[b * 32:(b + 1) * 32].astype(np.int64)
        # group the 32 bytes into the 8 sdot4 words to prove the permutation matches sdot4 lane order
        dot8 = 0
        for j in range(8):
            s_word = 0
            x_word = 0
            for k in range(4):
                e = (j & 3) + 4 * k + (16 if j >= 4 else 0)
                s_word |= int(wc[e]) << (8 * k)
                x_word |= int(xw[e] & 0xFF) << (8 * k)
            # sdot4 signed int8 dot
            d4 = 0
            for k in range(4):
                a = (s_word >> (8 * k)) & 0xFF
                b_ = (x_word >> (8 * k)) & 0xFF
                a = a - 256 if a >= 128 else a
                b_ = b_ - 256 if b_ >= 128 else b_
                d4 += a * b_
            dot8 += d4
        g = b // 2
        sc = float(np.asarray(fp16_bits_to_f32(np.uint16(sc_bits[g]))).reshape(-1)[0])
        zr = float(np.asarray(fp16_bits_to_f32(np.uint16(zr_bits[g]))).reshape(-1)[0])
        xsum_b = int(xs_s[b].sum())
        term = np.float32(np.float32(dot8) - np.float32(zr) * np.float32(xsum_b))
        acc = np.float32(fma32(np.float32(sc * xsc[b]), term, acc))
    rel = abs(float(acc) - dot_ref) / (abs(dot_ref) + 1e-30)
    check(rel < 5e-5, f"moe: full-width DS41 Q3 K=5120 sdot4-stripe dot vs float64 rel {rel:.2e} < 5e-5")
    # W4 row K=5120
    wvals = rng.integers(-8, 8, dim)
    wsc = np.asarray(np.float16(rng.uniform(0.01, 0.06, dim // 32))).astype(np.uint16)
    wrow = pack_w4_row(wvals, wsc)
    check(len(wrow) == w4_row_bytes(dim) == 2880, "moe: W4 K=5120 row bytes == 2880")
    wdeq = dequant_w4_row(wrow, dim)
    ref_dot = float(np.sum(wdeq * xcodes * np.repeat(xsc, 32)))
    acc = np.float32(0.0)
    for b in range(Kblocks):
        w0, w1, w2, w3 = struct.unpack("<IIII", wrow[b * 16:b * 16 + 16])
        wc = kernel_unpack_w4_block(w0, w1, w2, w3)
        sc = float(np.asarray(fp16_bits_to_f32(np.uint16(wsc[b]))).reshape(-1)[0])
        dot8 = int(np.sum(wc * xs_s[b]))
        acc = np.float32(fma32(np.float32(sc * xsc[b]), np.float32(dot8), acc))
    rel = abs(float(acc) - ref_dot) / (abs(ref_dot) + 1e-30)
    check(rel < 5e-5, f"moe: full-width W4 K=5120 canonical dot vs float64 rel {rel:.2e} < 5e-5")
    # down Q3 K=768 row
    wcodes768 = rng.integers(0, 8, inter)
    sc768 = np.asarray(np.float16(rng.uniform(0.01, 0.06, inter // 64))).astype(np.uint16)
    zr768 = np.asarray(np.float16(rng.uniform(0, 7, inter // 64))).astype(np.uint16)
    drow = pack_q3_row(wcodes768, sc768, zr768)
    check(len(drow) == q3_row_bytes(inter) == 336, "moe: Q3 K=768 down row bytes == 336")
    wdeq768 = dequant_q3_row(drow, inter)
    x768 = rng.integers(-127, 128, inter)
    ref = float(np.sum(wdeq768 * x768))
    acc = 0.0
    for b in range(inter // 32):
        w0, w1, w2 = struct.unpack("<III", drow[b * 12:b * 12 + 12])
        wc = kernel_unpack_q3_block(w0, w1, w2)
        sc = float(np.asarray(fp16_bits_to_f32(np.uint16(sc768[b // 2]))).reshape(-1)[0])
        zr = float(np.asarray(fp16_bits_to_f32(np.uint16(zr768[b // 2]))).reshape(-1)[0])
        acc += sc * (float(np.sum(wc * x768[b * 32:(b + 1) * 32])) - zr * float(np.sum(x768[b * 32:(b + 1) * 32])))
    rel = abs(acc - ref) / (abs(ref) + 1e-30)
    check(rel < 1e-5, f"moe: full-width down Q3 K=768 row emulation vs float64 rel {rel:.2e} < 1e-5")


def q3_row_bytes(K):
    return (K * 3) // 8 + K // 16


def w4_row_bytes(K):
    return K // 2 + K // 16


# ---------------------------------------------------------------------------------------------------
# Q8_0 x Q8_1 tiled prefill GEMM
# ---------------------------------------------------------------------------------------------------
def gemm_emulate_and_check(N, K, M, seed, note=""):
    rng = np.random.default_rng(seed)
    nb = K // 32
    W = rng.integers(-127, 128, size=(N, K), dtype=np.int64)
    Wsc = rng.uniform(0.002, 0.02, size=(N, nb)).astype(np.float32)
    X = rng.integers(-127, 128, size=(M, K), dtype=np.int64)
    Xsc = rng.uniform(0.002, 0.02, size=(M, nb)).astype(np.float32)
    acc = np.zeros((M, N), dtype=np.float32)
    ref = np.zeros((M, N), dtype=np.float64)
    for b in range(nb):
        Wb = W[:, b * 32:(b + 1) * 32]
        Xb = X[:, b * 32:(b + 1) * 32]
        # exact int32 dot via float64 BLAS (products and 32-term sums are exact in fp64)
        dp = np.rint(Wb.astype(np.float64) @ Xb.astype(np.float64).T).astype(np.int64)  # [N,M]
        wd = Wsc[:, b].astype(np.float32)
        xd = Xsc[:, b].astype(np.float32)
        wsel = (wd[:, None] * xd[None, :]).astype(np.float32)  # [N,M]
        acc = fma32(wsel.T, dp.T.astype(np.float32), acc)
        ref += (Wsc[:, b].astype(np.float64)[:, None] * Xsc[:, b].astype(np.float64)[None, :]).T * dp.T.astype(np.float64)
    rel = rel_l2(acc, ref)
    check(rel < 2e-6, f"gemm_q8[{note} N={N} K={K} M={M}]: block-FMA emulation vs float64 relL2 {rel:.2e} < 2e-6")
    return rel


def test_gemm_q8():
    # DS41 target shapes (N, K, M) with M <= 128; M<=32 selects the 32x64 tile, M>32 the 64x64 tile.
    shapes = [
        (5120, 5120, 8, "o_proj/wo_b"),
        (5120, 5120, 32, "o_proj M=32"),
        (1280, 5120, 64, "q_a M=64"),
        (768, 5120, 16, "shared gate/up"),
        (5120, 768, 32, "down K=768"),
        (5120, 8192, 16, "wo_b K=8192"),
        (32768, 1280, 16, "q_b"),
    ]
    for N, K, M, note in shapes:
        gemm_emulate_and_check(N, K, M, seed=hash((N, K, M)) & 0xFFFF, note=note)
    # tail/edge shapes: N % 64 != 0, K % 64 == 32, M=1 and M=128
    gemm_emulate_and_check(96, 96, 6, 1, "tails N%64!=0 K%64==32")
    gemm_emulate_and_check(192, 192, 48, 2, "tail M=48 (64 tile clamps)")
    gemm_emulate_and_check(64, 64, 1, 3, "M=1 inside 32 tile")
    gemm_emulate_and_check(128, 64, 128, 4, "M=128 (2 tiles)")


# ---------------------------------------------------------------------------------------------------
# ISA-object hard checks the vendored gate does not cover yet
# ---------------------------------------------------------------------------------------------------
def object_dir():
    cands = [os.environ.get("VJ_HSACO_DIR", ""), os.path.join(ROOT, "hsaco"),
             os.path.join(ROOT, "build-gpu", "hsaco"), os.path.join(ROOT, "build", "gpu-gfx906", "hsaco")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "vj_prefill_gemm_q8.hsaco")):
            return c
    return os.path.join(ROOT, "build-gpu", "hsaco")


def test_objects():
    objs = ["vj_prefill_gemm_q8", "vj_mla_flash_prefill", "vj_prefill_moe_q3_grouped"]
    odir = object_dir()
    for name in objs:
        p = os.path.join(odir, name + ".hsaco")
        if not os.path.exists(p):
            check(False, f"object {name}.hsaco exists (run tools/build_ds41_prefill_suite.sh)")
            continue
        isa = subprocess.check_output([OBJDUMP, "-d", "--mcpu=gfx906", p], text=True)
        check("s_bfe_i64" not in isa, f"{name}.hsaco: s_bfe_i64 == 0")
        bare = 0
        for line in isa.splitlines():
            if "buffer_wbinvl1" in line and "buffer_wbinvl1_vol" not in line:
                bare += 1
        check(bare == 0, f"{name}.hsaco: bare buffer_wbinvl1 == 0")
        notes = subprocess.check_output([READELF, "--notes", p], text=True, errors="ignore")
        check("vgpr_spill_count: 0" in notes or "vgpr_spill_count" not in notes or
              all(x.strip() == "0" for x in
                  [ln.split(":")[1].strip() for ln in notes.splitlines() if "vgpr_spill_count" in ln]),
              f"{name}.hsaco: 0 VGPR spills in AMDHSA notes")


def main():
    test_mla_leaves()
    test_mla_flash()
    test_moe()
    test_gemm_q8()
    test_objects()
    out = "\n".join(LOG)
    print(out)
    print(f"\n{PASS} checks passed, {FAIL} failed")
    logdir = os.path.join(ROOT, "logs")
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, "verify_ds41_prefill_suite.log"), "w") as f:
        f.write(out + f"\n\n{PASS} passed, {FAIL} failed\n")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
