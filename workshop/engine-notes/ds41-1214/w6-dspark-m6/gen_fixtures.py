#!/usr/bin/env python3
"""Write binary fixtures (inputs + expected outputs computed by the Python reference) for emu/test_kernels_emu.cpp.
    python3 -I gen_fixtures.py <WORK>     (numpy only; the FP4 table is parsed from the read-only reference convert.py)

Format: repeated [u32 name_len][name][u8 dtype 0=f32 1=u32 2=u16 3=u64 4=u8][u32 ndim][u64 dims...][raw little-endian data]
"""
import ast
import os
import re
import struct
import sys

import numpy as np

W = sys.argv[1]
sys.path.insert(0, W)
import dspark_ref as R  # noqa: E402

OUT = os.path.join(W, "build", "fixtures")
os.makedirs(OUT, exist_ok=True)
DT = {np.dtype(np.float32): 0, np.dtype(np.uint32): 1, np.dtype(np.uint16): 2, np.dtype(np.uint64): 3, np.dtype(np.uint8): 4}


class Fx:
    def __init__(self, name):
        self.f = open(os.path.join(OUT, name + ".bin"), "wb")

    def put(self, name, arr):
        a = np.ascontiguousarray(arr)
        assert a.dtype in DT, (name, a.dtype)
        nb = name.encode()
        self.f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<BI", DT[a.dtype], a.ndim))
        self.f.write(struct.pack("<%dQ" % a.ndim, *a.shape) + a.tobytes())

    def close(self):
        self.f.close()


def bf16_round(x):
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32)
    return (r << 16).view(np.float32), r.astype(np.uint16)


def f16_round(x):
    h = np.asarray(x, np.float32).astype(np.float16)
    return h.astype(np.float32), h.view(np.uint16)


rng = np.random.default_rng(1234)

# ---------------------------------------------------------------------------------- tropical words
vals = np.array([0.0, -0.0, 1.5, -1.5, 3e38, -3e38, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 7.0, 7.0], np.float32)
ids = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 129279, 12345], np.uint32)
fx = Fx("tropical")
fx.put("vals", vals)
fx.put("ids", ids)
fx.put("packed", R.pack_tropical(vals, ids).astype(np.uint64))
fx.close()

# ----------------------------------------------------------------------------------------- attention
fx = Fx("attn")
cases = [dict(Dh=512, rd=64, H=3, B=5, nwin=7, W=16), dict(Dh=512, rd=64, H=2, B=5, nwin=128, W=128),
         dict(Dh=256, rd=32, H=2, B=3, nwin=1, W=8)]
for ci, c in enumerate(cases):
    Dh, rd, H, B, nwin, Wn = c["Dh"], c["rd"], c["H"], c["B"], c["nwin"], c["W"]
    q = rng.standard_normal((B, H, Dh)).astype(np.float32)
    win, winb = f16_round(rng.standard_normal((Wn, Dh)))
    blk, blkb = f16_round(rng.standard_normal((B, Dh)))
    sink = (0.5 * rng.standard_normal(H)).astype(np.float32)
    cos, sin = R.rope_tables(rd, 64, 10000.0)
    cs, sn = cos[20:20 + B], sin[20:20 + B]
    keys = np.concatenate([win[:nwin], blk], 0)
    exp = R.block_attention_core(q, keys, sink, cs, sn, Dh ** -0.5, rd).astype(np.float32)
    p = f"c{ci}_"
    fx.put(p + "dims", np.array([B, H, Dh, rd, nwin, Wn], np.uint32))
    fx.put(p + "q", q); fx.put(p + "win", winb); fx.put(p + "blk", blkb); fx.put(p + "sink", sink)
    fx.put(p + "cos", cs.astype(np.float32)); fx.put(p + "sin", sn.astype(np.float32)); fx.put(p + "exp", exp)
fx.put("ncases", np.array([len(cases)], np.uint32))
fx.close()

# ------------------------------------------------------------------------------------ markov chain
V, Rk, D, B = 301, 16, 32, 5
fx = Fx("markov")
for variant in ("bf16", "f16"):
    rnd = bf16_round if variant == "bf16" else f16_round
    head, headb = rnd(rng.standard_normal((V, Rk)) * 0.7)
    emb, embb = rnd(rng.standard_normal((V, Rk)))
    wc = rng.standard_normal(D + Rk).astype(np.float32) * 0.4
    xh = rng.standard_normal((B, D)).astype(np.float32)
    base = (rng.standard_normal((B, V)) * 1.5).astype(np.float32)
    fx.put(f"{variant}_head", headb); fx.put(f"{variant}_embed", embb)
    fx.put(f"{variant}_confw", wc); fx.put(f"{variant}_xh", xh); fx.put(f"{variant}_base", base)
    anchor = 17
    out, logits, conf = R.markov_chain_ref(base, head, emb, anchor, xh, wc)
    fx.put(f"{variant}_ids", out.astype(np.uint32)); fx.put(f"{variant}_conf", conf)
    # truncation cases: derived from the actual confidences so every cut position (0..B-1) and 'no cut' occurs
    pm = 1.0 / (1.0 + np.exp(-conf.astype(np.float64)))
    cs_ = []
    for mode in (0, 1):
        for pmin in sorted(set([0.001, 0.999, 0.65, 0.5, 0.3, 0.8] + [float(p) + 1e-4 for p in pm] + [float(p) - 1e-4 for p in pm])):
            for mk in (1, 2):
                n_keep = R.truncate_by_confidence(conf, pmin, mk, "token" if mode == 0 else "cum")
                run, cut = 1.0, B
                for i, pi in enumerate(pm):
                    run *= pi
                    if (pi < pmin) if mode == 0 else (run < pmin):
                        cut = i
                        break
                cs_.append((mode, pmin, mk, n_keep, min(cut + 1, B)))
    fx.put(f"{variant}_cases_i", np.array([[c[0], c[2], c[3], c[4]] for c in cs_], np.uint32))
    fx.put(f"{variant}_cases_f", np.array([c[1] for c in cs_], np.float32))
fx.put("dims", np.array([V, Rk, D, B, 17], np.uint32))
fx.close()

# ------------------------------------------------------------------- fp4 union GEMV + swiglu + MoE
src = open("$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/convert.py").read()
tab = ast.literal_eval(re.search(r"FP4_TABLE = torch\.tensor\(\s*(\[.*?\])", src, re.S).group(1))
FP4 = np.array(tab, np.float64)
# cols_d = hidden (2112 > 2048 => 2 lane-loop passes), inter = 96 (%32), cols_d rows of w2 = 2112 (even), inter rows 96 (even);
# the odd-row guard is exercised separately below by using rows=inter-1 slices in the C++ test.
E, cols_d, inter = 5, 2112, 96
ntok, topk = 6, 2
def mk(rows, cols):
    codes = rng.integers(0, 16, size=(E, rows, cols), dtype=np.uint8)
    sc = rng.integers(122, 130, size=(E, rows, cols // 32), dtype=np.uint8)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    deq = FP4[codes] * np.repeat(2.0 ** (sc.astype(np.float64) - 127), 32, axis=-1)
    return packed, sc, deq
w1p, w1s, w1 = mk(inter, cols_d)
w3p, w3s, w3 = mk(inter, cols_d)
DOUT = 128                                                    # w2 output rows (kept small: emulation speed)
w2p, w2s, w2 = mk(DOUT, inter)
x_h, x_hb = f16_round(rng.standard_normal((ntok, cols_d)) * 0.5)
sel = np.stack([rng.permutation(E)[:topk] for _ in range(ntok)])           # [ntok, topk] distinct experts
rw = rng.random((ntok, topk)).astype(np.float32) + 0.2
routes = [(e, t, rw[t, j]) for t in range(ntok) for j, e in enumerate(sel[t])]
routes.sort(key=lambda r: (r[0], r[1]))
active = sorted(set(r[0] for r in routes))
offs, tok_idx, rweights = [0], [], []
for e in active:
    for (ee, t, w) in routes:
        if ee == e:
            tok_idx.append(t); rweights.append(w)
    offs.append(len(tok_idx))
rt_e = np.array([e for e in active for (ee, t, w) in routes if ee == e])
rt_t = np.array(tok_idx)
rw_a = np.array(rweights, np.float32)
LIM = 10.0
gate_r = np.stack([w1[e] @ x_h[t].astype(np.float64) for e, t in zip(rt_e, rt_t)])      # [R, inter]
up_r = np.stack([w3[e] @ x_h[t].astype(np.float64) for e, t in zip(rt_e, rt_t)])
act = np.minimum(gate_r, LIM)
act = act / (1 + np.exp(-act)) * np.clip(up_r, -LIM, LIM)                               # model.py Expert.forward
h_h = act.astype(np.float16).astype(np.float64)                                          # kernel stores h as fp16
y = np.zeros((ntok, DOUT))
for r, (e, t) in enumerate(zip(rt_e, rt_t)):
    y[t] += rw_a[r] * (w2[e] @ h_h[r])
fx = Fx("fp4")
fx.put("dims", np.array([E, inter, cols_d, ntok, len(active), len(tok_idx), DOUT], np.uint32))
for n, a in (("w1p", w1p), ("w1s", w1s), ("w3p", w3p), ("w3s", w3s), ("w2p", w2p), ("w2s", w2s)):
    fx.put(n, a)
fx.put("x", x_hb)
fx.put("active", np.array(active, np.uint32)); fx.put("offs", np.array(offs, np.uint32))
fx.put("tok", np.array(tok_idx, np.uint32)); fx.put("rw", rw_a)
fx.put("gate_r", gate_r.astype(np.float32)); fx.put("up_r", up_r.astype(np.float32))
fx.put("h", h_h.astype(np.float32)); fx.put("y", y.astype(np.float32))
fx.close()


# ---- second fp4 case: odd row count (row guard), short K (only 5 active lanes), 3 experts, an expert with 5 tokens (3 token passes)
E2, rows2, cols2, nt2 = 3, 71, 160, 7
codes = rng.integers(0, 16, size=(E2, rows2, cols2), dtype=np.uint8)
sc2 = rng.integers(122, 130, size=(E2, rows2, cols2 // 32), dtype=np.uint8)
pk2 = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
wd2 = FP4[codes] * np.repeat(2.0 ** (sc2.astype(np.float64) - 127), 32, axis=-1)
x2, x2b = f16_round(rng.standard_normal((nt2, cols2)))
rts = [(0, t) for t in (0, 1, 2, 3, 6)] + [(1, t) for t in (1, 4)] + [(2, t) for t in (0, 5, 6)]   # expert 0 has 5 tokens
rw2 = (rng.random(len(rts)) + 0.3).astype(np.float32)
offs2 = [0, 5, 7, 10]
tok2 = np.array([t for _, t in rts], np.uint32)
per_route = np.stack([wd2[e] @ x2[t].astype(np.float64) for e, t in rts])
y2 = np.zeros((nt2, rows2))
for r, (e, t) in enumerate(rts):
    y2[t] += rw2[r] * per_route[r]
fx = Fx("fp4b")
fx.put("dims", np.array([E2, rows2, cols2, nt2, 3, len(rts)], np.uint32))
fx.put("wp", pk2); fx.put("ws", sc2); fx.put("x", x2b)
fx.put("active", np.array([0, 1, 2], np.uint32)); fx.put("offs", np.array(offs2, np.uint32))
fx.put("tok", tok2); fx.put("rw", rw2)
fx.put("per_route", per_route.astype(np.float32)); fx.put("y", y2.astype(np.float32))
fx.close()

# ------------------------------------------------------------------ lm-head tropical + accept
Vh, Dh_, Mmax = 301, 1032, 6
Wh, Whb = bf16_round(rng.standard_normal((Vh, Dh_)) / np.sqrt(Dh_))
xh_ = rng.standard_normal((Mmax, Dh_)).astype(np.float32)
logit = xh_.astype(np.float64) @ Wh.astype(np.float64).T                                  # [M, V]
fx = Fx("head")
fx.put("dims", np.array([Vh, Dh_, Mmax], np.uint32))
fx.put("w", Whb); fx.put("x", xh_); fx.put("logits", logit.astype(np.float32))
tgt, _ = R.tropical_argmax_sharded(logit.astype(np.float32))
fx.put("target", tgt.astype(np.uint32))
acc_cases = []
for nk in (1, 2, 3, 4, 5):
    for k_ok in range(nk + 1):                               # first k_ok drafts match the target, the rest don't
        draft = [int(tgt[i]) if i < k_ok else int((tgt[i] + 1) % Vh) for i in range(nk)]
        em, k = R.accept_greedy(draft, tgt[:nk + 1])
        acc_cases.append((nk, draft + [0] * (5 - nk), k, em + [0] * (6 - len(em))))
fx.put("acc_nkeep", np.array([c[0] for c in acc_cases], np.uint32))
fx.put("acc_draft", np.array([c[1] for c in acc_cases], np.uint32))
fx.put("acc_nacc", np.array([c[2] for c in acc_cases], np.uint32))
fx.put("acc_emit", np.array([c[3] for c in acc_cases], np.uint32))
fx.close()
print("fixtures ->", OUT, sorted(os.listdir(OUT)))
