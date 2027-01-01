#!/usr/bin/env python3
"""Bit-exactness proof for tb_half_sum (ds_swizzle butterfly xor 16,8,4,2,1) vs the
lane-0 DPP form (xor16 swizzle, then v_add_f32 row_shl:8,4,2,1). Emulates both on a
64-lane wave in float32 and compares the value of lane 0 and lane 32 (the lanes stored)."""
import numpy as np
rng = np.random.default_rng(1234)
f32 = np.float32

def swz_xor(x, m):               # ds_swizzle bit-mode and=0x1F xor=m : lane i <- lane (i&31 ^ m) within its 32 group
    out = np.empty_like(x)
    for i in range(64):
        out[i] = x[(i & 32) | ((i & 31) ^ m)]
    return out

def old_half_sum(x):
    for m in (16, 8, 4, 2, 1):
        x = (x + swz_xor(x, m)).astype(f32)
    return x

def row_shl(x, n):               # DPP row_shl:n, bound_ctrl -> out-of-row reads 0
    out = np.zeros_like(x)
    for i in range(64):
        r, c = i & ~15, i & 15
        out[i] = x[r + c + n] if c + n < 16 else f32(0)
    return out

def new_half_sum(x):
    x = (x + swz_xor(x, 16)).astype(f32)
    for n in (8, 4, 2, 1):
        x = (x + row_shl(x, n)).astype(f32)
    return x

bad = 0
N = 200000
for it in range(N):
    kind = it % 4
    if kind == 0:   x = rng.standard_normal(64).astype(f32)
    elif kind == 1: x = (rng.standard_normal(64) * 10.0 ** rng.integers(-20, 20, 64)).astype(f32)
    elif kind == 2: x = rng.integers(-2**24, 2**24, 64).astype(f32) * f32(2.0 ** -12)
    else:           x = (rng.standard_normal(64) * (rng.random(64) < 0.3)).astype(f32)
    a, b = old_half_sum(x), new_half_sum(x)
    for lane in (0, 32):
        if a[lane].tobytes() != b[lane].tobytes():
            bad += 1
print("trials", N, "mismatching (lane0/lane32) bit patterns:", bad)
