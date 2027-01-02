#!/usr/bin/env python3
"""Measure 1/2/3-plane int8 (v_dot4_i32_i8) and packed FP16 (v_pk_fma_f16) accuracy
on REAL Hy4.1 activations (core/dump-first3/{en,de,code,tool}.hyg) and REAL Part 1 GGUF weights.
Small direct reads only (<20 MiB total).
"""
import os
import struct
import sys
import numpy as np

sys.path.insert(0, "/srv/dev/projects/hy41-flash/prefill/src/tools")
import hy41_golden  # noqa: E402

GGUF = "/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
DUMPS = "/srv/dev-bulk/builds/hy41/core/dump-first3"


def parse_gguf_index(path):
    with open(path, "rb") as f:
        magic, ver = struct.unpack("<4sI", f.read(8))
        assert magic == b"GGUF", magic
        nt, nk = struct.unpack("<QQ", f.read(16))

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf8", "replace")

        fmt_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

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


def read_q8_rows(path, data_off, info, n_rows):
    dims, ttype, off = info
    assert ttype == 8, f"expected Q8_0 (8), got {ttype}"
    cols = dims[0]
    nb = cols // 32
    row_bytes = nb * 34
    with open(path, "rb") as f:
        f.seek(data_off + off)
        raw = np.frombuffer(f.read(n_rows * row_bytes), dtype=np.uint8).reshape(n_rows, nb, 34)
    scales = raw[:, :, :2].copy().view(np.float16).reshape(n_rows, nb).astype(np.float64)
    quants = raw[:, :, 2:].view(np.int8).reshape(n_rows, nb, 32)
    return quants, scales


def read_iq4xs_rows(path, data_off, info, n_rows):
    dims, ttype, off = info
    assert ttype == 23, f"expected IQ4_XS (23), got {ttype}"
    cols = dims[0]
    nb = cols // 256
    row_bytes = nb * 136
    kvals = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)
    with open(path, "rb") as f:
        f.seek(data_off + off)
        raw = np.frombuffer(f.read(n_rows * row_bytes), dtype=np.uint8).reshape(n_rows, nb, 136)
    d = raw[:, :, :2].copy().view(np.float16).reshape(n_rows, nb).astype(np.float64)
    sh = raw[:, :, 2:4].copy().view(np.uint16).reshape(n_rows, nb)
    sl = raw[:, :, 4:8].copy().view(np.uint32).reshape(n_rows, nb)
    qs = raw[:, :, 8:].reshape(n_rows, nb, 8, 16)
    scales = np.empty((n_rows, nb, 8), dtype=np.float64)
    quants = np.empty((n_rows, nb, 8, 32), dtype=np.int8)
    for ib in range(8):
        ls = ((sl >> (4 * ib)) & 15) | (((sh >> (2 * ib)) & 3) << 4)
        scales[:, :, ib] = d * (ls.astype(np.int32) - 32)
        qlo = qs[:, :, ib, :] & 15
        qhi = qs[:, :, ib, :] >> 4
        quants[:, :, ib, :16] = kvals[qlo]
        quants[:, :, ib, 16:] = kvals[qhi]
    return quants.reshape(n_rows, cols // 32, 32), scales.reshape(n_rows, cols // 32)


def rel_l2(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def quant_planes(x, n_planes, per_blk32):
    """Quantize X [T, nb, 32] into n_planes int8 planes (signed [-127, 127]) with either
    per-row (per-token) or per-block-of-32 scale.
    Returns list of (q_int8 [T, nb, 32], scale_f32 [T, nb] or [T, 1]).
    """
    x64 = x.astype(np.float64)
    rem = x64.copy()
    planes = []
    for p in range(n_planes):
        if per_blk32:
            mx = np.max(np.abs(rem), axis=2, keepdims=True)
        else:
            mx = np.max(np.abs(rem), axis=(1, 2), keepdims=True)
        s = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(rem / s.astype(np.float64)), -127, 127).astype(np.int8)
        rem = rem - q.astype(np.float64) * s.astype(np.float64)
        planes.append((q, s))
    return planes


def eval_mat(name, W_q, W_s, X):
    """W_q: [R, nb, 32] int8, W_s: [R, nb] float64, X: [T, nb, 32] float32."""
    T, nb, _ = X.shape
    R = W_q.shape[0]
    W_f64 = W_q.astype(np.float64) * W_s[:, :, None]
    ref = np.einsum("rbk,tbk->tr", W_f64, X.astype(np.float64))

    # 1-ULP input nudge control
    u = X.view(np.uint32).copy()
    u ^= 1
    Xn = u.view(np.float32)
    y_nudge = np.einsum("rbk,tbk->tr", W_f64, Xn.astype(np.float64))
    err_nudge = rel_l2(y_nudge, ref)

    # FP32 baseline
    W_f32 = (W_q.astype(np.float32) * W_s.astype(np.float32)[:, :, None])
    y_f32 = np.einsum("rbk,tbk->tr", W_f32, X)
    err_f32 = rel_l2(y_f32, ref)

    res = {}
    for per_blk, tag in [(False, "row"), (True, "b32")]:
        for np_ in (1, 2, 3):
            planes = quant_planes(X, np_, per_blk)
            acc = np.zeros((T, R), dtype=np.float32)
            for q, s in planes:
                # Exact int32 dot4 per block of 32, then float scale
                dot = np.einsum("rbk,tbk->trb", W_q.astype(np.int32), q.astype(np.int32)).astype(np.float32)
                sc = W_s.astype(np.float32)[None, :, :] * s[:, :, 0][:, None, :]
                acc += np.sum(dot * sc, axis=2, dtype=np.float32)
            res[f"i8_{np_}p_{tag}"] = rel_l2(acc, ref)

    # Packed FP16: per-block FP16 dot -> FP32 acc (avoids FP16 sum overflow, models v_pk_fma_f16 inside block of 32)
    # Note: W_q * X_f16 in FP16 with per-block scale applied in FP32
    X_f16 = X.astype(np.float16)
    W_f16 = W_q.astype(np.float16)  # exact for all int8 [-127, 127]!
    # Pure FP16 dot within block of 32 (overflow check!)
    prod = (W_f16[None, :, :, :] * X_f16[:, None, :, :]).astype(np.float16)
    bdot = np.sum(prod, axis=3, dtype=np.float16)
    ovf = int(np.isinf(bdot).sum() + np.isnan(bdot).sum())
    y_f16_b32 = np.sum(bdot.astype(np.float32) * W_s.astype(np.float32)[None, :, :], axis=2, dtype=np.float32)
    res["pk16_b32"] = rel_l2(y_f16_b32, ref) if ovf == 0 else float("inf")

    # Scaled FP16: scale X per row so max|X|<=1 (prevents any FP16 overflow in W_q*X_f16!)
    mx = np.max(np.abs(X), axis=(1, 2), keepdims=True)
    sx = np.where(mx > 0, mx, 1.0).astype(np.float32)
    Xs_f16 = (X / sx).astype(np.float16)
    prods = (W_f16[None, :, :, :] * Xs_f16[:, None, :, :]).astype(np.float16)
    bdots = np.sum(prods, axis=3, dtype=np.float16)
    ovfs = int(np.isinf(bdots).sum() + np.isnan(bdots).sum())
    y_f16_sc = np.sum(bdots.astype(np.float32) * W_s.astype(np.float32)[None, :, :], axis=2, dtype=np.float32) * sx[:, 0, 0][:, None]
    res["pk16_sc"] = rel_l2(y_f16_sc, ref) if ovfs == 0 else float("inf")

    # Activation outlier stats
    rms = np.sqrt(np.mean(X.astype(np.float64) ** 2, axis=(1, 2)))
    peak_rms = float(np.max(np.max(np.abs(X), axis=(1, 2)) / (rms + 1e-30)))
    print(
        f"{name:<26s} pk/rms={peak_rms:5.1f} | nudge={err_nudge:.2e} f32={err_f32:.2e} | "
        f"1p_row={res['i8_1p_row']:.2e} 1p_b32={res['i8_1p_b32']:.2e} | "
        f"2p_row={res['i8_2p_row']:.2e} 2p_b32={res['i8_2p_b32']:.2e} | "
        f"3p_b32={res['i8_3p_b32']:.2e} | pk16={res['pk16_b32']:.2e}(ovf={ovf}) pk16sc={res['pk16_sc']:.2e}"
    )


def main():
    data_off, tensors = parse_gguf_index(GGUF)
    dumps = {c: hy41_golden.read(os.path.join(DUMPS, f"{c}.hyg")) for c in ("en", "de", "code", "tool")}

    def get_acts(rec, layer):
        arrs = []
        for c in ("en", "de", "code", "tool"):
            for k, v in sorted(dumps[c].items()):
                if k[0] == rec and k[1] == layer:
                    arrs.append(v.astype(np.float32))
        X = np.stack(arrs, axis=0)
        return X.reshape(X.shape[0], X.shape[1] // 32, 32)

    print("=== REAL ACTIVATIONS x REAL PART-1 GGUF WEIGHTS (12 real tokens: en/de/code/tool x 3 pos) ===")
    for L in (1, 15, 30, 41):
        X_a = get_acts("attn_norm", L)
        for tname in ("attn_q_a.weight", "attn_kv_a_mqa.weight", "attn_gate.weight"):
            fn = f"blk.{L}.{tname}"
            if fn in tensors:
                Wq, Ws = read_q8_rows(GGUF, data_off, tensors[fn], 128)
                eval_mat(f"L{L}.{tname.split('.')[0]}", Wq, Ws, X_a)
        X_q = get_acts("q_resid", L)
        fn = f"blk.{L}.attn_q_b.weight"
        if fn in tensors:
            Wq, Ws = read_q8_rows(GGUF, data_off, tensors[fn], 128)
            eval_mat(f"L{L}.attn_q_b", Wq, Ws, X_q)
        X_f = get_acts("ffn_norm", L)
        for tname in ("ffn_down_exps_proj.weight", "ffn_gate_shexp.weight"):
            fn = f"blk.{L}.{tname}"
            if fn in tensors:
                Wq, Ws = read_q8_rows(GGUF, data_off, tensors[fn], 128)
                eval_mat(f"L{L}.{tname.split('.')[0]}", Wq, Ws, X_f)
        # IQ4_XS expert gate on real moe_routed_in (L30, L41)
        fn = f"blk.{L}.ffn_gate_exps.weight"
        if fn in tensors and tensors[fn][1] == 23:
            X_m = get_acts("moe_routed_in", L)
            Wq, Ws = read_iq4xs_rows(GGUF, data_off, tensors[fn], 128)
            eval_mat(f"L{L}.iq4xs_gate", Wq, Ws, X_m)


if __name__ == "__main__":
    main()
