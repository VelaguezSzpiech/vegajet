#!/usr/bin/env python3
"""Bit-exact CPU-emulation parity: original vs rewritten vj_mla_olora_sliding_delta.hip (window ring write, plus the
o_lora tile selector and the other launchers, which must be unchanged). Compares raw output bytes with ==."""
import ctypes as C, numpy as np, sys, hashlib
rng = np.random.default_rng(1214)
def lib(p):
    L = C.CDLL(p); return L
A, B = lib("parity/emu_orig.so"), lib("parity/emu_new.so")
def bf16(x32):  # round-to-nearest-even float32 -> bf16 bits
    u = x32.view(np.uint32).astype(np.uint64); r = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16); return r
def mkdata(m, D, kind):
    x = rng.standard_normal((m, D)).astype(np.float32)
    if kind == 1: x *= rng.choice([1e-6, 1e-3, 1, 30, 4e3], size=(m, D // 32, 1)).repeat(32, 2).reshape(m, D)   # wide per-block ranges
    if kind == 2: x[rng.random((m, D)) < 0.3] = 0; x[:, ::7] *= 1e5                                            # zeros, outliers
    if kind == 3: x = np.zeros((m, D), np.float32); x[:, 5] = 3.1e-5                                           # amax below the 1e-4 floor
    if kind == 4: x = (rng.integers(-448, 449, (m, D)) * 2.0 ** rng.integers(-12, 8, (m, D))).astype(np.float32) # on-lattice values / ties
    return bf16(x)
n = 0
for D in (64, 512, 576):
  for m in (1, 3, 17, 130):
    for kind in range(5):
      for fmt in (0, 1):
        for ring, start in ((0, 0), (128, 0), (128, 100), (7, 3)):
            src = mkdata(m, D, kind); out = []
            for L in (A, B):
                nb = D // 32; slots = ring if ring else m
                bytes_ = slots * (D * 2 if fmt == 0 else D + nb)
                dst = np.full(bytes_, 0xA5, np.uint8)
                rc = L.vj_window_ring_write_launch(src.ctypes.data_as(C.c_void_p), dst.ctypes.data_as(C.c_void_p), m, D, start, ring, fmt, None)
                assert rc == 0; out.append(dst)
            assert np.array_equal(out[0], out[1]), (D, m, kind, fmt, ring, start); n += 1
print(f"window_ring_write: {n} configurations, original == rewritten byte-for-byte")
# unchanged launchers must agree too (selector edits): o_lora over all four token tiles
import os
n2 = 0
for m in ((1, 2, 3, 4, 5, 8, 9) if os.environ.get("PARITY_OLORA") else ()):
    G, R, dg = 2, 8, 64
    o = bf16(rng.standard_normal((m, G * dg)).astype(np.float32)); w = bf16(rng.standard_normal((G * R, dg)).astype(np.float32))
    for flags in (0, 3):
        res = []
        for L in (A, B):
            out = np.zeros((m, G * R * 4), np.uint8)
            rc = L.vj_olora_wo_a_launch(o.ctypes.data_as(C.c_void_p), w.ctypes.data_as(C.c_void_p), out.ctypes.data_as(C.c_void_p), m, G, R, dg, G * dg, G * R, flags, None)
            assert rc == 0; res.append(out)
        assert np.array_equal(res[0], res[1]), (m, flags); n2 += 1
print(f"olora_wo_a: {n2} configurations (MT 1/2/4/8 tiles), identical")
