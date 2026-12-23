#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Rung 1 offline tool: signed FITQ T3/32 (H128) -> VJ_Q2G64 2-bit repacker and error simulator.

CPU + numpy only. Reads a VJIDX001 pack read-only; never writes into a pack.

VJ_Q2G64 (ops/kernels/vj_ds41_q2.hpp, ops/kernels/vj_ds41_q2_dp4a_streamer.hip):
  * weight = (2c - 3) * s_g, c in 0..3, one FP16 scale per 64 consecutive K weights (2.25 bpw at K=5120);
  * the T3 weights are re-quantised in the kernel's own rotated basis (the signed H128 frame the
    GEMV consumes), so the activation frame, the inverse butterfly and the sign planes are unchanged;
  * lane == row: per 64-row block, codes [g][lane][16 B] then scales [p][lane][8 x f16] (p = g / 8,
    the last pack zero-padded when K / 64 is not a multiple of 8);
  * weight j of a group lives in dword j >> 4 at bit 8 * (j & 3) + 2 * ((j >> 2) & 3).

Sub-commands:
  selftest                       synthetic T3 rings -> quantise -> pack -> unpack -> exact oracle
  inspect --pack DIR --tensor N  decode one real T3 image, quantise, print error / KL-proxy JSON
  repack  --pack DIR --tensor N --out FILE   write the VJ_Q2G64 blob (+ JSON sidecar)
  oracle-file --out FILE         write an oracle fixture for `bench_q2_streamer --oracle FILE`
  ffn-fixture --out FILE         T3 banks -> expected Q2 banks + GU oracle rows for `bench_q2_ffn --fixture FILE`

Quantisers (--method): 'opt' (default; the exact per-group optimum used by the production
VJ_DS41_Q2_REPACK_AT_LOAD / vj_q2_overlay path, bit-identical in C++) and 'lloyd' (Rung 1 grid).

The KL figure is a per-projection *proxy* (second-order softmax KL of the projection outputs used as
logits); the bounded-quality budgets of MOONSHOT §6.3 are model-level and need the teacher-forced
eval on the rig. The proxy only ranks quantisers and flags hopeless ones offline.
"""
import argparse
import json
import re
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- T3 (tools/stage3/fitq_t3.py, numpy port)
T3_FMT = 0x4651000C
T3_SIGNED128 = 0x10080
T3_UNIT = np.float32(0.02089974470436573)
T3_CENTRE = np.float32(32347 / 256)
T3_K = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED] * 16, dtype=np.uint64)
MASK32 = np.uint64(0xFFFFFFFF)

# ---------------------------------------------------------------- Q2 format constants
GROUP = 64
LANES = 64
PACK = 8
ABI = 0x51324731  # "Q2G1", vjq2::abi_v1
FFN_ABI = 0x51324631  # "Q2F1", vjq2ffn::abi_v1 (production routed FFN + VJQ2OVL1 overlay)


def t3_size(rows, cols):
    if not all(0 < n <= 5120 and n % 128 == 0 for n in (rows, cols)):
        raise ValueError('invalid signed FITQ H128 geometry')
    return rows * cols // 256 * 96 + 2 * rows


def t3_unpack(codes, rows, cols):
    """uint8 [rows, cols] unsigned trellis bytes (syav::unpack order)."""
    end = 12 * np.arange(1, 65)
    j = (end - 1) // 32
    prev = (j - 1) % 24
    shift = ((-end) & 31).astype(np.uint64)
    words = np.frombuffer(codes, dtype='<u4').astype(np.uint64).reshape(-1, 24)
    state = ((words[:, j] >> shift) | (words[:, prev] << (np.uint64(32) - shift))) & MASK32
    product = (state * T3_K) & MASK32
    mixed = (product + (product & np.uint64(0x87878787)) * np.uint64(17)) & MASK32
    tiles = np.ascontiguousarray(mixed.astype('<u4')).view(np.uint8).reshape(rows // 16, cols // 16, 16, 16)
    return tiles.transpose(0, 2, 1, 3).reshape(rows, cols)


def t3_rotated(raw, rows, cols):
    """FP32 T3 weights in the kernel basis: ((q - centre) * unit) * row_scale, weight()'s roundings."""
    raw = bytes(raw)
    if len(raw) != t3_size(rows, cols):
        raise ValueError('invalid FITQ byte image size')
    end = len(raw) - 2 * rows
    scale = np.frombuffer(raw[end:], dtype='<f2').astype(np.float32)
    if not (np.isfinite(scale) & (scale != 0)).all():
        raise ValueError('bad FITQ row scale')
    q = t3_unpack(raw[:end], rows, cols).astype(np.float32)
    return ((q - T3_CENTRE) * T3_UNIT) * scale[:, None]


def synthetic_t3(rows, cols, seed):
    """Random rings decode to valid T3 weights (every bit pattern is a codeword)."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 1 << 32, size=rows * cols // 256 * 24, dtype=np.uint64).astype('<u4').tobytes()
    scale = (rng.uniform(0.5, 2.0, rows) * 0.05).astype('<f2').tobytes()
    return codes + scale


# ---------------------------------------------------------------- pack index (read-only)
class Pack:
    def __init__(self, directory):
        self.root = Path(directory)
        self.data = self.root / 'pack-0000.vjdata'
        raw = (self.root / 'pack.idx').read_bytes()
        magic, version, count, size = struct.unpack_from('<8sIQQ', raw)
        if (magic, version) != (b'VJIDX001', 1) or size != self.data.stat().st_size:
            raise ValueError('need single-shard VJIDX001 v1')
        self.entries, pos = {}, 28
        for _ in range(count):
            n, = struct.unpack_from('<I', raw, pos)
            pos += 4
            name = raw[pos:pos + n].decode()
            pos += n
            self.entries[name] = struct.unpack_from('<4Q4I', raw, pos)  # offset size rows cols group fmt disk flags
            pos += 48

    def t3(self, name):
        off, size, rows, cols, group, fmt, disk, flags = self.entries[name]
        if (fmt, group, flags) != (T3_FMT, T3_SIGNED128, 2) or size != t3_size(rows, cols) or \
                struct.unpack('<f', struct.pack('<I', disk))[0] != float(T3_UNIT):
            raise ValueError(f'{name}: not a signed FITQ T3 H128 record')
        with self.data.open('rb') as f:
            f.seek(off)
            raw = f.read(size)
        if len(raw) != size:
            raise EOFError(name)
        return raw, rows, cols


# ---------------------------------------------------------------- Q2 quantiser
LEVELS = np.array([-3.0, -1.0, 1.0, 3.0])


def _codes(w, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        c = np.rint((w / s[..., None] + 3.0) / 2.0)
    c = np.where(np.isfinite(c), c, 1.0)  # s == 0: any code, the level is 0 anyway
    return np.clip(c, 0, 3).astype(np.uint8)


def _sse(w, c, s):
    return ((w - (2.0 * c - 3.0) * s[..., None]) ** 2).sum(-1)


def quantize_q2(w, iters=3, grid=(0.70, 0.80, 0.90, 1.00, 1.10)):
    """w: [rows, K] float -> (codes uint8 [rows, K], scales float16 [rows, K/64]).

    Per group: scale grid around max|w|/3, then Lloyd steps s = <w,l>/<l,l>; the FP16 rounding of
    the final scale is applied before the last code assignment (the codes are optimal for the stored
    scale, not for the unrounded one)."""
    rows, k = w.shape
    if k % GROUP:
        raise ValueError('K must be a multiple of 64')
    g = w.astype(np.float64).reshape(rows, k // GROUP, GROUP)
    amax = np.abs(g).max(-1) / 3.0
    best_s = amax.copy()
    best_e = np.full(amax.shape, np.inf)
    for a in grid:
        s = amax * a
        for _ in range(iters):
            c = _codes(g, s)
            lv = 2.0 * c - 3.0
            den = (lv * lv).sum(-1)
            s = np.where(den > 0, (g * lv).sum(-1) / np.maximum(den, 1), 0.0)
            s = np.maximum(s, 0.0)
        e = _sse(g, _codes(g, s), s)
        better = e < best_e
        best_e = np.where(better, e, best_e)
        best_s = np.where(better, s, best_s)
    s16 = best_s.astype(np.float16)
    if not np.isfinite(s16).all():
        raise ValueError('scale overflows FP16')
    codes = _codes(g, s16.astype(np.float64))
    return codes.reshape(rows, k), s16


def quantize_q2_opt(w):
    """w: [rows, K] float -> (codes uint8 [rows, K], scales float16 [rows, K/64]).

    Global symmetric SSE optimum of every group including the FP16 rounding of its scale: with the
    magnitudes sorted descending, the outer level (|l| = 3) takes a prefix of m weights; for each m
    the best scale is N/D (N = sum|w| + 2 prefix_m, D = 64 + 8m), rounded to FP16, scored by the
    SSE gain s (2N - s D); the first maximum wins and the codes are re-assigned at that stored scale
    (outer iff |w| > 2s). Sequential prefix sums (np.cumsum) and the first-max tie break make this
    bit-identical to core/ds41_q2_routed.cpp quantize_group, the VJ_DS41_Q2_REPACK_AT_LOAD /
    vj_q2_overlay quantiser."""
    rows, k = w.shape
    if k % GROUP:
        raise ValueError('K must be a multiple of 64')
    g = np.asarray(w, dtype=np.float64).reshape(-1, GROUP)
    a = np.abs(g)
    c = np.cumsum(np.sort(a, axis=1)[:, ::-1], axis=1)
    prefix = np.concatenate([np.zeros((len(c), 1)), c], axis=1)  # [groups, 65]
    n = c[:, -1:] + 2.0 * prefix
    d = 64.0 + 8.0 * np.arange(GROUP + 1, dtype=np.float64)
    s = np.minimum(n / d, 65504.0).astype('<f2').astype(np.float64)
    idx = np.argmax(s * (2.0 * n - s * d), axis=1)
    best = s[np.arange(len(idx)), idx]
    outer = a > 2.0 * best[:, None]
    codes = np.where(g < 0, 1 - outer.astype(np.int64), 2 + outer.astype(np.int64)).astype(np.uint8)
    return codes.reshape(rows, k), best.astype('<f2').reshape(rows, k // GROUP)


QUANTIZERS = {'opt': quantize_q2_opt, 'lloyd': quantize_q2}


def dequant_q2(codes, scales):
    rows, k = codes.shape
    lv = (2.0 * codes.astype(np.float32) - 3.0).reshape(rows, k // GROUP, GROUP)
    return (lv * scales.astype(np.float32)[..., None]).reshape(rows, k)


# ---------------------------------------------------------------- VJ_Q2G64 layout
def block_bytes(k):
    g = k // GROUP
    return LANES * (g * 16 + -(-g // PACK) * 16)


def code_dword(j):
    return j >> 4


def code_shift(j):
    return 8 * (j & 3) + 2 * ((j >> 2) & 3)


def pack_q2(codes, scales):
    rows, k = codes.shape
    if rows % LANES or k % GROUP:
        raise ValueError('rows must be a multiple of 64 and K of 64')
    g = k // GROUP
    p = -(-g // PACK)
    # j = 16 i + 4 q + b  ->  dword i, bit 8 b + 2 q
    c = codes.astype(np.uint32).reshape(rows, g, 4, 4, 4)  # [row, g, i, q, b]
    sh = (8 * np.arange(4)[None, :] + 2 * np.arange(4)[:, None]).astype(np.uint32)  # [q, b]
    words = (c << sh).sum(axis=(3, 4), dtype=np.uint32)  # [row, g, 4]
    sc = np.zeros((rows, p * PACK), dtype='<f2')
    sc[:, :g] = scales
    out = bytearray()
    for b in range(rows // LANES):
        blk_w = words[b * LANES:(b + 1) * LANES].transpose(1, 0, 2)  # [g, lane, 4]
        blk_s = sc[b * LANES:(b + 1) * LANES].reshape(LANES, p, PACK).transpose(1, 0, 2)  # [p, lane, 8]
        out += np.ascontiguousarray(blk_w).astype('<u4').tobytes()
        out += np.ascontiguousarray(blk_s).tobytes()
    assert len(out) == rows // LANES * block_bytes(k)
    return bytes(out)


def unpack_q2(blob, rows, k):
    g = k // GROUP
    p = -(-g // PACK)
    bb = block_bytes(k)
    if len(blob) != rows // LANES * bb:
        raise ValueError('blob size')
    codes = np.zeros((rows, k), dtype=np.uint8)
    scales = np.zeros((rows, g), dtype=np.float16)
    j = np.arange(GROUP)
    for b in range(rows // LANES):
        raw = blob[b * bb:(b + 1) * bb]
        w = np.frombuffer(raw[:g * LANES * 16], dtype='<u4').reshape(g, LANES, 4)
        s = np.frombuffer(raw[g * LANES * 16:], dtype='<f2').reshape(p, LANES, PACK)
        cw = (w[:, :, code_dword(j)] >> code_shift(j).astype(np.uint32)) & 3  # [g, lane, 64]
        codes[b * LANES:(b + 1) * LANES] = cw.transpose(1, 0, 2).reshape(LANES, k)
        scales[b * LANES:(b + 1) * LANES] = s.transpose(1, 0, 2).reshape(LANES, p * PACK)[:, :g]
    return codes, scales


# ---------------------------------------------------------------- exact kernel oracle (K = 5120 streamer)
def _round_f32(r):
    """Correctly rounded (ties-to-even) binary32 of a rational."""
    d = np.float32(float(r))
    cands = [np.nextafter(d, np.float32(-np.inf)), d, np.nextafter(d, np.float32(np.inf))]
    best = None
    for c in cands:
        if not np.isfinite(c):
            continue
        err = abs(Fraction(float(c)) - r)
        key = (err, int(np.array(c, dtype=np.float32).view(np.uint32)) & 1)
        if best is None or key < best[0]:
            best = (key, c)
    return np.float32(best[1])


def _fma32(a, b, c):
    return _round_f32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def make_act(x_int8):
    """Kernel activation frame: int8[K] then int32 nx3[K/64] = -3 * group sum."""
    x = np.asarray(x_int8, dtype=np.int8)
    nx3 = (-3 * x.astype(np.int32).reshape(-1, GROUP).sum(-1)).astype('<i4')
    return x.tobytes() + nx3.tobytes()


def q2_row_oracle(codes_row, scales_row, act, act_scale):
    """vj_ds41_q2_dp4a_streamer decode for one row: t_g = sum (2c-3) x (exact int), acc = fma(s_g, t_g, acc)."""
    k = codes_row.size
    x = np.frombuffer(act[:k], dtype=np.int8).astype(np.int64)
    t = ((2 * codes_row.astype(np.int64) - 3) * x).reshape(-1, GROUP).sum(-1)
    acc = np.float32(0)
    for g in range(t.size):
        acc = _fma32(np.float32(scales_row[g]), np.float32(t[g]), acc)
    return np.float32(acc * np.float32(act_scale))


# ---------------------------------------------------------------- error / KL proxy
def kl_proxy(y_ref, y_q, tau):
    """Second-order softmax KL(p_ref || p_q) of projection outputs used as logits / tau (nats)."""
    z = y_ref / tau
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    d = (y_q - y_ref) / tau
    m = (p * d).sum(-1, keepdims=True)
    return float((0.5 * (p * (d - m) ** 2).sum(-1)).mean())


def evaluate(w_ref, codes, scales, seed=0, tokens=64):
    w_q = dequant_q2(codes, scales).astype(np.float64)
    w_r = w_ref.astype(np.float64)
    err = w_q - w_r
    rel_mse = float((err ** 2).sum() / (w_r ** 2).sum())
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, w_r.shape[1]))
    y_r, y_q = x @ w_r.T, x @ w_q.T
    out_rel = float(((y_q - y_r) ** 2).sum() / (y_r ** 2).sum())
    tau = float(y_r.std()) / 2.0  # logit std 2: a peaked, LM-head-like softmax
    return {
        'weight_rel_mse': rel_mse,
        'weight_snr_db': -10 * math.log10(max(rel_mse, 1e-30)),
        'output_rel_mse': out_rel,
        'cosine': float((y_q * y_r).sum() / math.sqrt((y_q ** 2).sum() * (y_r ** 2).sum())),
        'kl_proxy_nats': kl_proxy(y_r, y_q, tau),
        'codes_hist': np.bincount(codes.ravel(), minlength=4).tolist(),
    }


def bpw(k):
    return block_bytes(k) * 8 / (LANES * k)


def t3_bpw(rows, cols):
    return t3_size(rows, cols) * 8 / (rows * cols)


# ---------------------------------------------------------------- CLI
def cmd_selftest(_):
    rows, cols = 128, 5120
    raw = synthetic_t3(rows, cols, 7)
    w = t3_rotated(raw, rows, cols)
    codes, scales = quantize_q2(w)
    blob = pack_q2(codes, scales)
    c2, s2 = unpack_q2(blob, rows, cols)
    assert (c2 == codes).all() and (s2.view(np.uint16) == scales.view(np.uint16)).all()
    rep = evaluate(w, codes, scales)
    rep.update(rows=rows, cols=cols, q2_bpw=bpw(cols), t3_bpw=t3_bpw(rows, cols), blob_bytes=len(blob))
    print(json.dumps(rep))


def cmd_inspect(a, write=None):
    pack = Pack(a.pack)
    raw, rows, cols = pack.t3(a.tensor)
    w = t3_rotated(raw, rows, cols)
    codes, scales = QUANTIZERS[a.method](w)
    rep = evaluate(w, codes, scales, tokens=a.tokens)
    rep['method'] = a.method
    rep.update(tensor=a.tensor, rows=rows, cols=cols, q2_bpw=bpw(cols), t3_bpw=t3_bpw(rows, cols),
               t3_bytes=len(raw), q2_bytes=rows // LANES * block_bytes(cols))
    if write:
        blob = pack_q2(codes, scales)
        Path(write).write_bytes(blob)
        Path(write + '.json').write_text(json.dumps(dict(rep, format='VJ_Q2G64', abi=hex(ABI)), indent=1))
    print(json.dumps(rep))


def cmd_oracle_file(a):
    """Fixture for bench_q2_streamer --oracle.
    T3OR, tiles, rings[tiles x 24 u32], signed bytes[tiles x 256]; then Q2OR, blocks, act_scale,
    act[5440], blocks x 92160 B and the Python oracle outputs (float32 bits) the C++ oracle must match."""
    rows, k = 64 * a.blocks, 5120
    rng = np.random.default_rng(a.seed)
    w = t3_rotated(synthetic_t3(rows, k, a.seed), rows, k)
    codes, scales = quantize_q2(w)
    x = rng.integers(-127, 128, k).astype(np.int8)
    act = make_act(x)
    act_scale = np.float32(1 / 127)
    blob = pack_q2(codes, scales)
    out = np.array([q2_row_oracle(codes[r], scales[r], act, act_scale) for r in range(rows)], dtype='<f4')
    # T3 section: random rings (16 rows x 16 cols per tile), expected signed bytes (q ^ 0x80) row-major.
    tiles = a.tiles
    ring = rng.integers(0, 1 << 32, tiles * 24, dtype=np.uint64).astype('<u4').tobytes()
    q = t3_unpack(ring, 16, 16 * tiles).reshape(16, tiles, 16).transpose(1, 0, 2) ^ 0x80
    t3 = struct.pack('<4sI', b'T3OR', tiles) + ring + np.ascontiguousarray(q).astype(np.uint8).tobytes()
    head = struct.pack('<4sIf', b'Q2OR', a.blocks, float(act_scale))
    data = t3 + head + act + blob + out.tobytes()
    Path(a.out).write_bytes(data)
    print(json.dumps({'oracle_file': a.out, 'rows': rows, 't3_tiles': tiles, 'bytes': len(data)}))


# ---------------------------------------------------------------- production FFN fixture (tests/bench_q2_ffn)
FFN_DIM, FFN_INTER = 5120, 768


def t3_bank_slice(rows, cols, experts, seed):
    """`experts` synthetic signed T3 records of one TP3 rank slice (rows x cols), concatenated."""
    return b''.join(synthetic_t3(rows, cols, seed + e) for e in range(experts))


def ffn_gu_group(w, i):
    """vjq2ffn::gu_group: wave w's i-th group (packs 2w, 2w+1, then 4 groups of the tail packs)."""
    return 16 * w + i if i < 16 else 48 + 4 * w + i


def ffn_gu_ref_row(codes, scales, x, act_scale, lane_row):
    """vj_ds41_q2_gu_raw for one output row: four wave partials of 20 groups each (exact fma chain
    from +0 in ffn_gu_group order), summed in wave order, times the frame act_scale (exact model)."""
    t = ((2 * codes[lane_row].astype(np.int64) - 3) * x.astype(np.int64)).reshape(-1, GROUP).sum(-1)
    total = None
    for w in range(4):
        acc = np.float32(0)
        for i in range(20):
            g = ffn_gu_group(w, i)
            acc = _fma32(np.float32(scales[lane_row, g]), np.float32(t[g]), acc)
        total = acc if total is None else _round_f32(Fraction(float(total)) + Fraction(float(acc)))
    return _round_f32(Fraction(float(total)) * Fraction(float(act_scale)))


def cmd_ffn_fixture(a):
    """Fixture for `bench_q2_ffn --fixture FILE` (C++ repack + kernel oracle, bit-exact):
    Q2FX, experts, seed; per kind (gate, up, down): T3 bank bytes, expected Q2 bank bytes (opt
    quantiser, VJ_Q2G64 layout); then one GU frame (8 B header + 5120 int8), ids[6], and the
    Python exact-model outputs of rows `--rows` of every slot's gate and up planes."""
    rng = np.random.default_rng(a.seed)
    out = bytearray(struct.pack('<4sII', b'Q2FX', a.experts, a.seed))
    banks = {}
    for kind, (rows, cols) in enumerate(((FFN_INTER, FFN_DIM), (FFN_INTER, FFN_DIM), (FFN_DIM, FFN_INTER))):
        t3 = t3_bank_slice(rows, cols, a.experts, a.seed + 1000 * kind)
        q2 = []
        dec = []
        step = t3_size(rows, cols)
        for e in range(a.experts):
            w = t3_rotated(t3[e * step:(e + 1) * step], rows, cols)
            codes, scales = quantize_q2_opt(w)
            q2.append(pack_q2(codes, scales))
            dec.append((codes, scales))
        banks[kind] = dec
        blob = b''.join(q2)
        out += struct.pack('<QQ', len(t3), len(blob)) + t3 + blob
    x = rng.integers(-127, 128, FFN_DIM).astype(np.int8)
    act_scale = np.float32(rng.uniform(0.001, 0.05))
    ids = rng.choice(a.experts, 6, replace=False).astype('<i4')
    out += struct.pack('<fi', float(act_scale), int(x.astype(np.int64).sum())) + x.tobytes() + ids.tobytes()
    rows = [int(r) for r in a.rows.split(',')]
    out += struct.pack('<I', len(rows))
    for slot in range(6):
        for proj in range(2):
            codes, scales = banks[proj][int(ids[slot])]
            for r in rows:
                y = ffn_gu_ref_row(codes, scales, x, act_scale, r)
                out += struct.pack('<IIIf', slot, proj, r, float(y))
    Path(a.out).write_bytes(bytes(out))
    print(json.dumps({'ffn_fixture': a.out, 'experts': a.experts, 'bytes': len(out), 'rows': rows}))


# ---------------------------------------------------------------- vj_q2_overlay cross-check (read-only)
OVL_KINDS = {0: ('w1', 'gate'), 1: ('w3', 'up'), 2: ('w2', 'down')}
Q2_INTER, Q2_DIM, SIGN_TAIL = 768, 5120, 1472


def _bank_names(pack, layer, w):
    pat = re.compile(rf'^layers\.{layer}\.ffn\.experts\.(\d+)\.{w}\.weight$')
    hits = sorted((int(m.group(1)), n) for n in pack.entries for m in [pat.match(n)] if m)
    return [n for _, n in hits]


def _source_fp(pack, names):
    """WeightStreamer::fitq_bank_source(content=true): FNV-1a over every expert's index entry and its
    record's last 96 + 2 rows bytes (last H128 ring + the fp16 s_row plane)."""
    h = 0xcbf29ce484222325
    with pack.data.open('rb') as f:
        for n in names:
            off, size, rows, cols, group, fmt, _disk, _flags = pack.entries[n]
            tail = 96 + 2 * rows
            f.seek(off + size - tail)
            blob = f.read(tail)
            for b in n.encode() + b'\0' + struct.pack('<6Q', off, size, rows, cols, group, fmt) + blob:
                h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def cmd_check_overlay(a):
    """Independently re-derive vj_q2_overlay entries from the pack (numpy decode + opt quantiser)."""
    pack = Pack(a.pack)
    raw = Path(a.overlay).read_bytes()
    magic, version, abi, quant, count, index_off, data_off, size = struct.unpack_from('<8s4I3Q', raw)
    if magic != b'VJQ2OVL1' or version != 2 or abi != FFN_ABI or quant != 1 or size != len(raw):
        raise ValueError('not a VJQ2OVL1 v2 overlay for this ABI')
    picks = [int(e) for e in a.experts.split(',')]
    rep = dict(overlay=a.overlay, entries=count, checked=[], bit_exact=True)
    for i in range(count):
        e = raw[index_off + 128 * i:index_off + 128 * (i + 1)]
        name = e[:64].split(b'\0', 1)[0].decode()
        layer, rank, kind, experts, r0, r1, c0, c1 = struct.unpack_from('<i7I', e, 64)
        fp, off, nbytes, _ck = struct.unpack_from('<4Q', e, 96)
        w = OVL_KINDS[kind][0]
        names = _bank_names(pack, layer, w)
        ok_fp = len(names) == experts and _source_fp(pack, names) == fp
        if kind == 2:
            k, rows, eb = Q2_INTER, Q2_DIM, Q2_DIM // LANES * block_bytes(Q2_INTER)
        else:
            k, rows, eb = Q2_DIM, Q2_INTER, Q2_INTER // LANES * block_bytes(Q2_DIM)
        ok_size = nbytes == experts * eb + (SIGN_TAIL if kind == 2 else 0)
        row = dict(name=name, rank=rank, experts=experts, source_fp_match=ok_fp, size_match=ok_size, experts_checked=[])
        for x in [x % experts for x in picks]:
            t3, trows, tcols = pack.t3(names[x])
            full = t3_rotated(t3, trows, tcols)
            wsl = full[:, c0:c1] if kind == 2 else full[r0:r1, :]
            codes, scales = quantize_q2_opt(wsl)
            want = pack_q2(codes, scales)
            got = raw[off + x * eb:off + (x + 1) * eb]
            row['experts_checked'].append(dict(expert=x, bit_exact=got == want))
        if kind == 2:  # the sign tail rides along unchanged (stock dout/gi/go/di signs)
            row['tail_bytes'] = SIGN_TAIL
        good = ok_fp and ok_size and all(c['bit_exact'] for c in row['experts_checked'])
        rep['bit_exact'] &= good
        rep['checked'].append(row)
    print(json.dumps(rep))
    return 0 if rep['bit_exact'] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    for name in ('inspect', 'repack'):
        p = sub.add_parser(name)
        p.add_argument('--pack', required=True)
        p.add_argument('--tensor', required=True)
        p.add_argument('--tokens', type=int, default=64)
        p.add_argument('--method', choices=sorted(QUANTIZERS), default='opt')
        if name == 'repack':
            p.add_argument('--out', required=True)
    p = sub.add_parser('ffn-fixture')
    p.add_argument('--out', required=True)
    p.add_argument('--experts', type=int, default=8)
    p.add_argument('--seed', type=int, default=21)
    p.add_argument('--rows', default='0,1,63,64,383,767')
    p = sub.add_parser('check-overlay')
    p.add_argument('--pack', required=True)
    p.add_argument('--overlay', required=True)
    p.add_argument('--experts', default='0,1,-1')
    p = sub.add_parser('oracle-file')
    p.add_argument('--out', required=True)
    p.add_argument('--blocks', type=int, default=2)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--tiles', type=int, default=64)
    a = ap.parse_args(argv)
    if a.cmd == 'selftest':
        cmd_selftest(a)
    elif a.cmd == 'inspect':
        cmd_inspect(a)
    elif a.cmd == 'repack':
        cmd_inspect(a, write=a.out)
    elif a.cmd == 'ffn-fixture':
        cmd_ffn_fixture(a)
    elif a.cmd == 'check-overlay':
        return cmd_check_overlay(a)
    else:
        cmd_oracle_file(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
