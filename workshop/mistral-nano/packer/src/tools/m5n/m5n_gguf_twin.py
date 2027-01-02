#!/usr/bin/env python3
"""Tiny twin of the published GGUF with exact tensor geometry and four blocks, written sparse.
  m5n_gguf_twin.py REAL_GGUF_OR_HEADER OUT.gguf [--blocks 0,3,4,40] [--experts 64]
Metadata (tokenizer included) is copied from the real file; per-block arrays are sliced to the chosen blocks.
Weights are random but valid. Only the first --experts experts of each bank and the first 4096 vocabulary rows are
written (the rest are holes = zero weights); exp_probs_b is raised for the written experts so routing picks them."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m5n_gguf_min import Head, nbytes, SCALAR  # noqa: E402

VOCAB_ROWS = 4096


def slice_kv(t, raw, n_blocks, keep):
    """A per-block array (length n_blocks) keeps only the chosen blocks' entries."""
    if t != 9:
        return raw
    et, n = struct.unpack("<IQ", raw[:12])
    if n != n_blocks or et not in SCALAR:
        return raw
    w = SCALAR[et]
    return struct.pack("<IQ", et, len(keep)) + b"".join(raw[12 + i * w:12 + (i + 1) * w] for i in keep)


def q8(rng, shape):
    n = int(np.prod(shape))
    blk = np.zeros((n // 32, 34), np.uint8)
    blk[:, :2] = np.frombuffer(np.full(n // 32, 0.02 / np.sqrt(shape[-1] / 64) / 40, np.float16).tobytes(),
                               np.uint8).reshape(-1, 2)
    blk[:, 2:] = rng.integers(-40, 41, (n // 32, 32), np.int8).view(np.uint8)
    return blk


def mxfp4(rng, shape):
    n = int(np.prod(shape))
    blk = rng.integers(0, 256, (n // 32, 17), np.uint8)
    blk[:, 0] = rng.integers(118, 123, n // 32, np.uint8)
    return blk


def main():
    src, out = sys.argv[1], sys.argv[2]
    opt = dict(zip(sys.argv[3::2], sys.argv[4::2]))
    keep = [int(x) for x in opt.get("--blocks", "0,3,4,40").split(",")]
    n_exp = int(opt.get("--experts", "64"))
    g = Head(src)
    n_blocks = next(struct.unpack("<I", v)[0] for k, _, v in g.kv if k.endswith(".block_count"))
    rng = np.random.default_rng(0)

    tensors = []  # (new name, source name, shape, type)
    for name, (shape, t, _) in g.tensors.items():
        if name.startswith("blk."):
            _, b, rest = name.split(".", 2)
            if int(b) not in keep:
                continue
            tensors.append((f"blk.{keep.index(int(b))}.{rest}", name, shape, t))
        else:
            tensors.append((name, name, shape, t))

    def s(x):
        return struct.pack("<Q", len(x)) + x

    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(g.kv)))
    for k, t, v in g.kv:
        if k.endswith(".block_count"):
            v = struct.pack("<I", len(keep))
        head += s(k.encode()) + struct.pack("<I", t) + slice_kv(t, v, n_blocks, keep)
    off, offs = 0, []
    for new, _, shape, t in tensors:
        head += s(new.encode()) + struct.pack("<I", len(shape))
        head += struct.pack(f"<{len(shape)}Q", *reversed(shape)) + struct.pack("<IQ", t, off)
        offs.append(off)
        off = (off + nbytes(shape, t) + g.align - 1) // g.align * g.align
    base = (len(head) + g.align - 1) // g.align * g.align
    with open(out, "wb") as f:
        f.write(head)
        f.truncate(base + off)
        for (new, _, shape, t), o in zip(tensors, offs):
            f.seek(base + o)
            leaf = new.split(".", 2)[-1] if new.startswith("blk.") else new
            if t == 39:
                for e in range(min(n_exp, shape[0])):
                    f.write(mxfp4(rng, shape[1:]).tobytes())
            elif t == 8:
                sh = shape
                if new in ("token_embd.weight", "output.weight"):
                    sh = (VOCAB_ROWS,) + shape[1:]
                for i in range(0, sh[0], 1024):
                    f.write(q8(rng, (min(1024, sh[0] - i),) + sh[1:]).tobytes())
            elif t == 0:
                n = int(np.prod(shape))
                if leaf.startswith("exp_probs_b"):
                    a = np.zeros(n, np.float32)
                    a[:n_exp] = 10.0
                elif "hc_" in leaf and "mix" in leaf:
                    a = np.eye(3, dtype=np.float32).ravel() * 0.95
                elif "norm" in leaf and not leaf.endswith("bias"):
                    a = np.ones(n, np.float32)
                elif leaf == "ssm_a.weight":
                    a = -np.ones(n, np.float32)
                elif "hc_" in leaf:
                    a = np.full(n, 0.5, np.float32)
                elif leaf == "ssm_conv1d.weight":
                    a = (rng.standard_normal(n) * 0.3).astype(np.float32)
                else:
                    a = (rng.standard_normal(n) / np.sqrt(shape[-1])).astype(np.float32)
                f.write(a.tobytes())
            else:
                raise SystemExit(f"{new}: unexpected type {t}")
    st = os.stat(out)
    print(f"{out}: {len(tensors)} tensors, {len(keep)} blocks, logical {st.st_size / 1e9:.2f} GB, "
          f"on disk {st.st_blocks * 512 / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
