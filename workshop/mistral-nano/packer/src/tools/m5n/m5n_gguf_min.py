#!/usr/bin/env python3
"""Minimal GGUF header reader/writer (metadata kept as raw bytes), used by the twin generator and the byte check."""
import struct

SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2), 39: (32, 17)}  # ggml id: (block elements, block bytes)


class Head:
    def __init__(self, path):
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF"
            self.version, n_t, n_kv = struct.unpack("<IQQ", f.read(20))

            def u(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

            def skip(t):
                if t == 8:
                    f.seek(u("Q"), 1)
                elif t == 9:
                    et, n = u("I"), u("Q")
                    if et in SCALAR:
                        f.seek(n * SCALAR[et], 1)
                    else:
                        for _ in range(n):
                            skip(et)
                else:
                    f.seek(SCALAR[t], 1)

            self.kv = []  # (key, type, raw value bytes)
            for _ in range(n_kv):
                k = f.read(u("Q")).decode()
                t = u("I")
                a = f.tell()
                skip(t)
                b = f.tell()
                f.seek(a)
                self.kv.append((k, t, f.read(b - a)))
            raw = []
            for _ in range(n_t):
                name = f.read(u("Q")).decode()
                nd = u("I")
                ne = [u("Q") for _ in range(nd)]
                raw.append((name, ne, u("I"), u("Q")))
            align = next((struct.unpack("<I", v)[0] for k, _, v in self.kv if k == "general.alignment"), 32)
            self.align = align
            base = (f.tell() + align - 1) // align * align
        # shape is numpy order (slowest first); offset is absolute
        self.tensors = {n: (tuple(reversed(ne)), t, base + o) for n, ne, t, o in raw}


def nbytes(shape, t):
    n = 1
    for d in shape:
        n *= d
    be, bb = TYPES[t]
    return n // be * bb
