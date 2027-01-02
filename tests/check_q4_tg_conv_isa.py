#!/usr/bin/env python3
"""Run compiled stock and tiled gfx906 kernels in IronGate. Never opens a GPU.

Usage: python3 tests/check_q4_tg_conv_isa.py path/vj_q4_lin_attn.co path/vj_q4_tg_conv.co
Input data are synthetic; QK/V dimensions and row counts use TP=3 dispatch shapes.
"""
import argparse
import os
from pathlib import Path
import struct
import sys

import numpy as np

os.environ.setdefault("SIM_NOPAUSE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "irongate"))
import card
import isa


def run(code, name, block, qk, value, rows, position, baseline):
    n_heads, nseq = 2 * qk + value, len(rows)
    width, count = n_heads * 128, sum(rows)
    # The source header defines a by-value LinAttnStepKA. Pointers occupy
    # fields 0..20; the remaining live scalar descriptors follow at offset 168.
    a = bytearray(208)
    mem = []
    outs = []
    for arg, original in baseline.items():
        data = np.ascontiguousarray(original).copy()
        va = 0x100000000000 + arg * 0x10000000
        struct.pack_into("<Q", a, arg * 8, va)
        mem.append((va, data.view(np.uint8)))
        if arg in (0, 8):
            outs.append(data)
    struct.pack_into("<6If3I", a, 168, count, qk, value, width, width, value * 128, 1.e-6, nseq, 0, 0)
    res = card.launch(code, name, bytes(a), (n_heads * block, nseq, 1), (block, 1, 1), mem, dry=False, threads=4)
    if any(card.soft.last):
        raise ValueError(f"{name} out-of-bounds counters {card.soft.last}")
    return outs, res


def compare(stock, tiled, qk, value, rows, position):
    rng = np.random.default_rng(42 + sum(rows))
    width, nseq, count = (2 * qk + value) * 128, len(rows), sum(rows)
    ids = np.repeat(np.arange(nseq, 0, -1, dtype=np.uint32), rows)
    p = np.concatenate([np.arange(position + 3*i, position + 3*i + r, dtype=np.uint32) for i, r in enumerate(rows)])
    entries = {0: rng.uniform(-2, 2, count * width).astype("<f4"), 4: rng.uniform(-1, 1, width * 4).astype("<f4"),
               8: rng.uniform(-2, 2, (nseq + 1) * width * 4).astype("<f4"), 13: ids,
               14: np.cumsum([0, *rows], dtype=np.uint32), 15: p}
    old, r0 = run(stock, "vj_q4_lin_conv", 128, qk, value, rows, position, entries)
    new, r1 = run(tiled, "vj_q4_tg_conv", 512, qk, value, rows, position, entries)
    for a, b in zip(old, new):
        if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
            raise AssertionError(f"ISA result differs at {np.sum(a.view(np.uint32) != b.view(np.uint32))} cells")
    # Rule out a trivial pass from two no-op launches: check every Q and K row's norm,
    # and verify all four final raw history slots plus the unused slot's sentinel.
    qkv = new[0].reshape(count, -1, 128)
    qkn = np.sum(qkv[:, :2 * qk, :] ** 2, axis=-1)
    if not np.all(np.abs(qkn - 1.) < 2.e-5):
        raise AssertionError("Q/K normalization invariant failed")
    ring = entries[8].copy().reshape(nseq + 1, 4, width)
    raw = entries[0].reshape(count, width)
    for i in range(count):
        ring[ids[i], p[i] % 4] = raw[i]
    if not np.array_equal(ring.ravel().view(np.uint32), new[1].view(np.uint32)):
        raise AssertionError("terminal ring/untouched slot changed")
    print(f"PASS QK={qk} V={value} rows={rows} IEEE equality; SIMULATED convolution only: {r0['us']:.2f} -> {r1['us']:.2f} us", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock")
    parser.add_argument("candidate")
    args = parser.parse_args()
    stock, candidate = isa.Code(args.stock), isa.Code(args.candidate)
    for qk, value in ((6, 12), (5, 10)):
        for rows, pos in (([7], 4102), ([8], 4095), ([17], 32767), ([32], 1024), ([64], 8192), ([128], 16384), ([9, 2, 16], 1035)):
            compare(stock, candidate, qk, value, rows, pos)
