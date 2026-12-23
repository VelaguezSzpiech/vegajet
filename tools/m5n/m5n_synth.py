#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Real-shape synthetic GGUF for layer parity before (or without) the weights:
  m5n_synth.py HEADER_ONLY.GGUF OUT.GGUF --layers 6
HEADER_ONLY is the published file's header truncated (sparse) to its full size. OUT stays sparse: only the
tensors of blocks < N and the global ones get random data."""
import argparse
import re
import subprocess

import numpy as np

import m5n_gguf as G

ap = argparse.ArgumentParser()
ap.add_argument("header")
ap.add_argument("out")
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--fixed-router", action="store_true", help="bias 10 experts per block: no near-tie selections")
ap.add_argument("--mtp", action="store_true", help="also fill the MTP block (blk.40)")
a = ap.parse_args()
subprocess.check_call(["cp", "--sparse=always", a.header, a.out])
g = G.GGUF(a.out)
rng = np.random.default_rng(5)
done = 0
with open(a.out, "r+b") as f:
    for name, (shape, t, off) in g.tensors.items():
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if m and int(m[1]) >= a.layers and not (a.mtp and int(m[1]) == 40):
            continue
        kind = m[2] if m else name
        n = int(np.prod(shape))
        f.seek(off)
        if t == 8:                                              # Q8_0 {f16 d; i8 q[32]}
            sigma = 0.05 if name == "token_embd.weight" else shape[-1] ** -0.5
            left = n // 32
            while left:
                k = min(left, 1 << 20)
                blk = rng.integers(-127, 128, (k, 34), np.int8)
                blk[:, :2] = np.full((k, 1), sigma / 73, np.float16).view(np.int8)
                f.write(blk.tobytes())
                left -= k
        elif t == 39:                                           # MXFP4 {u8 e; u8 qs[16]}
            left = n // 32
            while left:
                k = min(left, 1 << 20)
                blk = rng.integers(0, 256, (k, 17), np.uint8)
                blk[:, 0] = rng.integers(120, 123, k)
                f.write(blk.tobytes())
                left -= k
        else:
            assert t == 0, (name, t)
            u = lambda lo, hi: rng.uniform(lo, hi, n)
            if kind.endswith("_mix.weight"):
                v = np.diag(u(0.95, 0.99)[:3]).ravel()
            elif "_read" in kind:
                v = u(0.3, 0.7)
            elif kind.endswith("_write.weight"):
                v = u(0.5, 1.5)
            elif kind == "ssm_a.weight":
                v = -u(0.01, 0.5)
            elif kind == "ssm_dt.bias":
                v = rng.normal(-2, 1, n)
            elif kind == "ssm_conv1d.weight":
                v = rng.normal(0, 0.5, n)
            elif kind in ("ffn_gate_inp.weight", "exp_probs_b.bias", "indexer.proj.weight"):
                v = rng.normal(0, 0.02, n)
            elif kind.endswith(".bias"):
                v = rng.normal(0, 0.1, n)
            else:
                v = u(0.9, 1.1)
            if a.fixed_router and kind == "exp_probs_b.bias":
                v = np.zeros(n)
                v[rng.choice(n, 10, replace=False)] = 10
            f.write(v.astype(np.float32).tobytes())
        done += g.nbytes(name)
print(f"{a.out}: {done / 2**30:.2f} GiB of random tensors, blocks < {a.layers}")
