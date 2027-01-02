#!/usr/bin/env python3
"""Whole-layer FFN accuracy test on REAL Part-1 GGUF weights + REAL activations (dump-first3/en.hyg).
Compares FP32, 1-ULP input nudge control, 2-plane int8 dot4 (per-blk32, 256x shift), and 3-plane int8 dot4
across the FULL FFN sub-block of Layer 30 (routed_down + 16 IQ4_XS routed experts + routed_up + shared expert)
with router kept in FP32 (per COMMON.md PREFILL MAY USE).
"""
import os
import struct
import sys
import numpy as np

sys.path.insert(0, "/srv/dev/projects/hy41-flash/prefill/src/tools")
import hy41_golden  # noqa: E402

GGUF = "/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
DUMPS = "/srv/dev-bulk/builds/hy41/core/dump-first3"
KVALS_IQ4XS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)


def parse_gguf_index(path):
    with open(path, "rb") as f:
        magic, _ = struct.unpack("<4sI", f.read(8))
        assert magic == b"GGUF"
        nt, nk = struct.unpack("<QQ", f.read(16))
        fmt_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def read_str():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf8", "replace")

        def skip_val(t):
            if t == 8:
                read_str()
            elif t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(n):
                        read_str()
                else:
                    f.seek(n * struct.calcsize("<" + fmt_map[et]), 1)
            else:
                f.seek(struct.calcsize("<" + fmt_map[t]), 1)

        align = 32
        for _ in range(nk):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<" + fmt_map[t], f.read(struct.calcsize("<" + fmt_map[t])))[0]
            else:
                skip_val(t)
        tensors = {}
        for _ in range(nt):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)
        pos = f.tell()
        data_off = (pos + align - 1) // align * align
    return data_off, tensors


def read_q8_all(path, data_off, info):
    dims, ttype, off = info
    assert ttype == 8
    cols, rows = dims[0], dims[1]
    nb = cols // 32
    with open(path, "rb") as f:
        f.seek(data_off + off)
        raw = np.frombuffer(f.read(rows * nb * 34), dtype=np.uint8).reshape(rows, nb, 34)
    sc = raw[:, :, :2].copy().view(np.float16).reshape(rows, nb).astype(np.float32)
    q = raw[:, :, 2:].view(np.int8).reshape(rows, nb, 32)
    return q, sc


def read_iq4xs_expert(path, data_off, info, e_idx):
    dims, ttype, off = info
    assert ttype == 23
    cols, rows = dims[0], dims[1]
    nb = cols // 256
    exp_bytes = rows * nb * 136
    with open(path, "rb") as f:
        f.seek(data_off + off + e_idx * exp_bytes)
        raw = np.frombuffer(f.read(exp_bytes), dtype=np.uint8).reshape(rows, nb, 136)
    d = raw[:, :, :2].copy().view(np.float16).reshape(rows, nb).astype(np.float32)
    sh = raw[:, :, 2:4].copy().view(np.uint16).reshape(rows, nb)
    sl = raw[:, :, 4:8].copy().view(np.uint32).reshape(rows, nb)
    qs = raw[:, :, 8:].reshape(rows, nb, 8, 16)
    sc = np.empty((rows, nb, 8), dtype=np.float32)
    q = np.empty((rows, nb, 8, 32), dtype=np.int8)
    for ib in range(8):
        ls = ((sl >> (4 * ib)) & 15) | (((sh >> (2 * ib)) & 3) << 4)
        sc[:, :, ib] = d * (ls.astype(np.int32) - 32)
        q[:, :, ib, :16] = KVALS_IQ4XS[qs[:, :, ib, :] & 15]
        q[:, :, ib, 16:] = KVALS_IQ4XS[qs[:, :, ib, :] >> 4]
    return q.reshape(rows, cols // 32, 32), sc.reshape(rows, cols // 32)


def matvec(Wq, Ws, x, mode):
    """Wq: [R, nb, 32] int8, Ws: [R, nb] f32, x: [cols] f32/f64."""
    nb = Wq.shape[1]
    if mode == "f64":
        W = Wq.astype(np.float64) * Ws.astype(np.float64)[:, :, None]
        return W.reshape(Wq.shape[0], -1) @ x.astype(np.float64)
    if mode == "f32":
        W = (Wq.astype(np.float32) * Ws[:, :, None]).reshape(Wq.shape[0], -1)
        return (W @ x.astype(np.float32)).astype(np.float32)
    xb = x.astype(np.float32).reshape(nb, 32)
    mx = np.max(np.abs(xb), axis=1, keepdims=True)
    s0 = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float32)
    inv0 = np.where(mx > 0, 127.0 / mx, 0.0).astype(np.float32)
    q0 = np.clip(np.rint(xb * inv0), -127, 127).astype(np.int8)
    rem1 = xb - q0.astype(np.float32) * s0
    sh = 254.0 if mode == "3p" else 256.0
    s1 = (s0 / sh).astype(np.float32)
    q1 = np.clip(np.rint(rem1 * (inv0 * sh)), -127, 127).astype(np.int8)
    d0 = np.einsum("rbk,bk->rb", Wq.astype(np.int32), q0.astype(np.int32)).astype(np.float32)
    d1 = np.einsum("rbk,bk->rb", Wq.astype(np.int32), q1.astype(np.int32)).astype(np.float32)
    acc = np.sum((d0 * (Ws * sh) + d1 * Ws) * s1[:, 0][None, :], axis=1, dtype=np.float32)
    if mode == "3p":
        rem2 = rem1 - q1.astype(np.float32) * s1
        s2 = (s1 / sh).astype(np.float32)
        q2 = np.clip(np.rint(rem2 * (inv0 * sh * sh)), -127, 127).astype(np.int8)
        d2 = np.einsum("rbk,bk->rb", Wq.astype(np.int32), q2.astype(np.int32)).astype(np.float32)
        acc += np.sum((d2 * (Ws / sh)) * s1[:, 0][None, :], axis=1, dtype=np.float32)
    return acc


def silu_clamp(g, v, clamp=None, is_f64=False):
    if clamp is not None:
        g = np.minimum(g, clamp)
        v = np.clip(v, -clamp, clamp)
    if is_f64:
        return (g / (1.0 + np.exp(-g))) * v
    return (g / (1.0 + np.exp(-g.astype(np.float32)))).astype(np.float32) * v


def rel_l2(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def main():
    data_off, tensors = parse_gguf_index(GGUF)
    d = hy41_golden.read(os.path.join(DUMPS, "en.hyg"))
    L = 30
    x_in = d[("ffn_norm", L, 16)].astype(np.float32)
    ids = d[("ffn_moe_topk", L, 16)].astype(np.int32)
    wts = d[("ffn_moe_weights_scaled", L, 16)].astype(np.float32)
    print(f"Loaded real L{L} pos=16 ffn_norm (pk/rms={np.max(np.abs(x_in))/np.sqrt(np.mean(x_in**2)):.1f}), top16={ids.tolist()}")

    # Load all dense FFN matrices of Layer 30 + the 16 active IQ4_XS experts
    rd = read_q8_all(GGUF, data_off, tensors[f"blk.{L}.ffn_routed_down.weight"])
    ru = read_q8_all(GGUF, data_off, tensors[f"blk.{L}.ffn_routed_up.weight"])
    sg = read_q8_all(GGUF, data_off, tensors[f"blk.{L}.ffn_gate_shexp.weight"])
    su = read_q8_all(GGUF, data_off, tensors[f"blk.{L}.ffn_up_shexp.weight"])
    sd = read_q8_all(GGUF, data_off, tensors[f"blk.{L}.ffn_down_shexp.weight"])
    exps = []
    for e in ids:
        eg = read_iq4xs_expert(GGUF, data_off, tensors[f"blk.{L}.ffn_gate_exps.weight"], int(e))
        eu = read_iq4xs_expert(GGUF, data_off, tensors[f"blk.{L}.ffn_up_exps.weight"], int(e))
        ed = read_iq4xs_expert(GGUF, data_off, tensors[f"blk.{L}.ffn_down_exps.weight"], int(e))
        exps.append((eg, eu, ed))

    def run_ffn(x, mode):
        is64 = mode == "f64"
        u = matvec(*rd, x, mode)
        acc = np.zeros(1536, dtype=np.float64 if is64 else np.float32)
        for j, (eg, eu, ed) in enumerate(exps):
            g = matvec(*eg, u, mode)
            v = matvec(*eu, u, mode)
            a = silu_clamp(g, v, 10.0, is64)
            o = matvec(*ed, a, mode)
            acc = acc + (float(wts[j]) if is64 else wts[j]) * o
        routed = matvec(*ru, acc, mode)
        sh_g = matvec(*sg, x, mode)
        sh_v = matvec(*su, x, mode)
        sh_a = silu_clamp(sh_g, sh_v, None, is64)
        shared = matvec(*sd, sh_a, mode)
        return routed + shared

    y_ref = run_ffn(x_in, "f64")
    y_f32 = run_ffn(x_in, "f32")
    u_bits = x_in.view(np.uint32).copy()
    u_bits ^= 1
    y_nudge = run_ffn(u_bits.view(np.float32), "f32")
    y_2p = run_ffn(x_in, "2p")
    y_3p = run_ffn(x_in, "3p")

    e_f32 = rel_l2(y_f32, y_ref)
    e_nudge_vs_f32 = rel_l2(y_nudge, y_f32)
    e_2p_vs_f32 = rel_l2(y_2p, y_f32)
    e_3p_vs_f32 = rel_l2(y_3p, y_f32)
    print(f"WHOLE FFN LAYER {L} (en pos=16, real weights):")
    print(f"  f32 vs f64:         {e_f32:.2e}")
    print(f"  1-ULP nudge vs f32: {e_nudge_vs_f32:.2e}")
    print(f"  dot4_2p vs f32:     {e_2p_vs_f32:.2e}  ({e_2p_vs_f32 / (e_nudge_vs_f32 + 1e-30):.1f}x nudge)")
    print(f"  dot4_3p vs f32:     {e_3p_vs_f32:.2e}  ({e_3p_vs_f32 / (e_nudge_vs_f32 + 1e-30):.1f}x nudge)")


if __name__ == "__main__":
    main()
