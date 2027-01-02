#!/usr/bin/env python3
"""Independent NumPy decode of one I8-packed FP4 + F8_E8M0 tensor -> raw little-endian FP32 (row-major, logical [R, 2C]).
Written from the format definition only (OCP MX: E2M1 magnitudes {0,.5,1,1.5,2,3,4,6}, sign = bit 3, low nibble is
the even column, one 2^(e-127) scale per 32 logical columns). Does not import or share any code with vj_fp8_pack."""
import json, struct, sys
import numpy as np
shard, name, out = sys.argv[1:4]
with open(shard, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
    def load(k, dt):
        m = hdr[k]; a, b = m["data_offsets"]; f.seek(base + a)
        return np.frombuffer(f.read(b - a), dtype=dt).reshape(m["shape"])
    assert hdr[name]["dtype"] == "I8" and hdr[name.replace(".weight", ".scale")]["dtype"] == "F8_E8M0"
    w = load(name, np.uint8); s = load(name.replace(".weight", ".scale"), np.uint8)
R, C2 = w.shape; C = 2 * C2
assert s.shape == (R, C // 32), (s.shape, R, C)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
def val(nib): return E2M1[nib & 7] * np.where(nib & 8, np.float32(-1), np.float32(1))
v = np.empty((R, C), dtype=np.float32)
v[:, 0::2] = val(w & 0x0F); v[:, 1::2] = val(w >> 4)
scale = np.ldexp(np.float32(1), s.astype(np.int32) - 127).astype(np.float32)   # exact power of two
assert not (s == 255).any()
v = (v.reshape(R, C // 32, 32) * scale[:, :, None]).reshape(R, C)
v.astype("<f4").tofile(out)
print(f"{name} [{R},{C2}]I8 -> [{R},{C}] fp32 -> {out}")
