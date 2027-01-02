#!/usr/bin/env python3
"""How many bits must a prefill activation keep? Whole FFN of layer 30, real weights, real activations, several tokens.
Scheme h20: x = (d0 * 2^12 + d1 * 2^4 + d2) * s, one s per token and 32 columns; d0, d1 signed 8 bit, d2 signed 4 bit.
  d0, d1 times the full 8-bit weight (v_dot4), d2 times the top 4 bits of the weight only (v_dot8): 20 instead of 32 instructions per 32 columns.
  The part cut from the weight has mean 7.5: a constant per token and block (7.5 * sum d2) puts it back.
x20: the same 20 bits with the full weight in every digit."""
import sys, os, numpy as np
sys.path.insert(0, "/srv/dev/projects/hy41-flash/prefill/work/tools")
import layer_2p_nudge_test as T
base = T.matvec
def matvec(Wq, Ws, x, mode):
    if mode in ("f64", "f32", "2p", "3p"): return base(Wq, Ws, x, mode)
    if mode == "z22":                                                            # 8 + 8 + 6 bits, last sum shifted into the middle one: no overflow, 24 products
        nb = Wq.shape[1]; xb = x.astype(np.float64).reshape(nb, 32); mx = np.abs(xb).max(1); top = 127 * 2**14 + 127 * 64 + 31
        s = np.where(mx > 0, mx / top, 1.0).astype(np.float32); v = np.clip(np.rint(xb / s[:, None].astype(np.float64)), -top, top).astype(np.int64)
        d2 = ((v + 32) & 63) - 32; hi = np.einsum("rbk,bk->rb", Wq.astype(np.int64), (v - d2) >> 6) + (np.einsum("rbk,bk->rb", Wq.astype(np.int64), d2) >> 6)
        assert abs(hi).max() < 2**31
        return np.sum((hi.astype(np.float32) * (s[None, :] * np.float32(64))) * Ws, axis=1, dtype=np.float32)
    nb = Wq.shape[1]; xb = x.astype(np.float64).reshape(nb, 32); mx = np.abs(xb).max(1)
    top = 127 * 4096 + 127 * 16 + 7
    s = np.where(mx > 0, mx / top, 1.0).astype(np.float32)
    v = np.clip(np.rint(xb / s[:, None].astype(np.float64)), -top, top).astype(np.int64)
    d2 = ((v + 8) & 15) - 8; r = (v - d2) >> 4; d1 = ((r + 128) & 255) - 128; d0 = (r - d1) >> 8
    assert abs(d0).max() <= 128 and ((d0 * 4096 + d1 * 16 + d2) == v).all()
    W = Wq.astype(np.int64)
    hi = np.einsum("rbk,bk->rb", W, d0 * 256 + d1)
    if mode == "x20": lo = np.einsum("rbk,bk->rb", W, d2); tot = hi * 16 + lo
    else:
        lo = np.einsum("rbk,bk->rb", W >> 4, d2) + np.rint(7.5 / 16 * d2.sum(1)).astype(np.int64)[None, :]
        tot = (hi + lo) * 16
        assert abs(hi + lo).max() < 2**31
    return np.sum((tot.astype(np.float32) * s[None, :]) * Ws, axis=1, dtype=np.float32)
T.matvec = matvec
def grid(name, width):                                                           # code book from the C++ table: bytes, little endian
    import re
    t = open("/srv/dev/projects/hy41-flash/pq2/src/core/hy41_iq_grids.hpp").read(); m = re.search(name + r"\s*\[\s*\d*\s*\]\s*=\s*\{(.*?)\}", t, re.S)
    v = [int(a, 16) for a in re.findall(r"0x[0-9a-fA-F]+", m[1])]; return np.array(v, dtype="<u8" if width == 8 else "<u4").view(np.uint8).reshape(len(v), width).astype(np.int16)
def signs(bits7):                                                                # 7 stored signs, the eighth makes their number even
    b = (bits7[..., None] >> np.arange(7)) & 1; return 1 - 2 * np.concatenate([b, b.sum(-1, keepdims=True) & 1], -1).astype(np.int16)
def read_expert(path, off, info, e):
    dims, typ, at = info
    if typ == 23: return T.read_iq4xs_expert(path, off, info, e)
    size = {16: 66, 18: 98}[typ]; rows, nb = dims[1], dims[0] // 256
    with open(path, "rb") as f: f.seek(off + at + e * rows * nb * size); raw = np.frombuffer(f.read(rows * nb * size), np.uint8).reshape(rows, nb, size)
    d = raw[:, :, :2].copy().view(np.float16).astype(np.float32)
    if typ == 16: a = raw[:, :, 2:].copy().view("<u4").reshape(rows, nb, 8, 2); idx = raw[:, :, 2:].reshape(rows, nb, 8, 8)[..., :4]; sg = a[..., 1]; q = grid("iq2xxs_grid", 8)[idx]; k = 0.125
    else: idx = raw[:, :, 2:66].reshape(rows, nb, 8, 8); sg = raw[:, :, 66:].copy().view("<u4").reshape(rows, nb, 8); q = grid("iq3xxs_grid", 4)[idx].reshape(rows, nb, 8, 4, 8); k = 0.25
    q = q * signs(np.stack([(sg >> (7 * i)) & 127 for i in range(4)], -1)); sc = d * k * (2 * (sg >> 28).astype(np.float32) + 1)
    return q.astype(np.int8).reshape(rows, dims[0] // 32, 32), sc.reshape(rows, dims[0] // 32)
def main():
    off, ten = T.parse_gguf_index(T.GGUF); L = int(os.environ.get("LAYER", 30))
    q8 = lambda n: T.read_q8_all(T.GGUF, off, ten[f"blk.{L}.{n}.weight"])
    rd, ru, sg, su, sd = map(q8, ("ffn_routed_down", "ffn_routed_up", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"))
    modes = tuple(os.environ.get("MODES", "nudge h20 x20 z22 3p").split()); tot = {m: [] for m in modes}
    for case in sys.argv[1:] or ("en", "de", "code", "tool"):
        d = T.hy41_golden.read(os.path.join(T.DUMPS, case + ".hyg"))
        for pos in sorted(k[2] for k in d if k[0] == "ffn_norm" and k[1] == L)[-1:]:
            x = d[("ffn_norm", L, pos)].astype(np.float32); ids = d[("ffn_moe_topk", L, pos)].astype(int); wt = d[("ffn_moe_weights_scaled", L, pos)].astype(np.float32)
            ex = lambda e: [read_expert(T.GGUF, off, ten[f"blk.{L}.ffn_{n}_exps.weight"], int(e)) for n in ("gate", "up", "down")]
            def run(x, m):
                only = m[4:].split("+") if m[:4] in ("h20:", "mix:") else None; rest = "3p" if m.startswith("mix:") else "f32"; M = lambda p: m if only is None else ("h20" if p in only else rest)   # mix: 20 bits there, three digits elsewhere
                u = matvec(*rd, x, M("rd")); a = np.zeros(1536, np.float32)
                for j, (g, v, o) in enumerate(map(ex, ids)): a = a + wt[j] * matvec(*o, T.silu_clamp(matvec(*g, u, M("up")), matvec(*v, u, M("up")), 10.0), M("down"))
                return matvec(*ru, a, M("ru")) + matvec(*sd, T.silu_clamp(matvec(*sg, x, M("shared")), matvec(*su, x, M("shared"))), M("shared"))
            f = run(x, "f32"); n = x.view(np.uint32).copy(); n ^= 1
            ref = d.get(("ffn_out", L, pos)); print(f"layer {L} fp32 against the engine dump:", "no reference" if ref is None else f"{T.rel_l2(f, ref.astype(np.float32)):.2e}")
            row = {m: T.rel_l2(run(n.view(np.float32), "f32") if m == "nudge" else run(x, m), f) for m in modes}
            for m in modes: tot[m].append(row[m])
            print(case, pos, " ".join(f"{m} {row[m]:.2e}" + ("" if m == "nudge" else f" ({row[m] / row['nudge']:.1f}x)") for m in modes), flush=True)
    r = {m: float(np.sqrt(np.mean(np.square(tot[m])))) for m in modes}
    print("RMS over tokens:", " ".join(f"{m} {r[m]:.2e} ({r[m] / r['nudge']:.1f}x)" for m in modes))
main()
