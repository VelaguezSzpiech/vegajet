#!/usr/bin/env python3
# Layer-by-layer rounding-order diagnosis for the DFly2.1 draft step on the CPU:
# runs the same case inputs in float32 and float64 (FP16 cache storage in both) and prints relL2 per layer.
import os, struct, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_dfly_ref as R

D = 3072; M = 7; POOL = 4; KV = 576; H = 32

def load_dfin(path):
    f = open(path, 'rb'); assert f.read(8) == b'DFIN1\0\0\0'
    h = struct.unpack('<9I', f.read(36))
    pos, bonus, m_, cap, nl, _a, _b, _c, npool = h
    head = np.frombuffer(f.read(D * 4), np.float32).copy()
    rope = np.frombuffer(f.read(m_ * 64 * 4), np.float32).copy()
    pools = np.frombuffer(f.read(npool * 4), np.uint32).copy()
    cache = np.frombuffer(f.read(nl * cap * KV * 2), np.uint16).reshape(nl, cap * KV).copy()
    return pos, bonus, head, rope, pools, cache

def hist_halves(cache, pos):
    out = []
    for il in range(5):
        c = cache[il]
        rows = np.zeros((pos, KV), np.float32)
        for p in range(pos):
            tile = p // POOL; k = p % POOL
            idx = (tile * KV + np.arange(KV)) * POOL + k
            vals = c[idx]
            half = vals.view(np.float16).astype(np.float32)
            lat = half[:512]
            inter = half[512:]
            kp = np.empty(64, np.float32)
            kp[:32] = inter[0::2]
            kp[32:] = inter[1::2]
            rows[p] = np.concatenate([lat, kp])
        out.append(rows)
    return out

def make_attention(F, fixed=None):
    def layer_attention(w, i, x, a, hist):
        p = f"{i}.self_attn."
        n = R.rms(x) * w[f"{i}.input_layernorm.weight"]
        pos = a + np.arange(len(x))
        q, own = R.q_kv(w, i, n, pos)
        own = own.astype(np.float16).astype(F)
        if fixed is not None: own = np.asarray(fixed[i], F)
        rows = np.concatenate([hist, own])
        mask = np.ones((len(x), len(hist) + len(x)), bool)
        mask[:, len(hist):] = np.tril(np.ones((len(x), len(x)), bool))
        o = R.attend(q, rows, mask, w[p + "kv_b_proj.weight"].reshape(H, R.NOPE + R.VD, R.LAT), w[p + "learnable_sink_param"])
        gate = n @ w[p + "linear_gate.weight"].T
        o = o.reshape(len(x), H * R.VD) * (F(1) / (F(1) + np.exp(-gate)))
        y = R.rms(o @ w[p + "o_proj.weight"].T) * w[p + "post_proj_norm.weight"]
        return y, own
    return layer_attention

def run(F, W, T, pos, bonus, head, hist, fixed=None):
    R.F = F
    la = make_attention(F, fixed)
    e = np.stack([T.embed(bonus)] + [T.embed(R.MASK)] * (M - 1)).astype(F)
    x = R.fuse(W, e, np.asarray(head, F))
    r = 0; trace = []
    for i in range(5):
        x = x + r; r = x
        y, own = la(W, i, x, pos, np.asarray(hist[i], F))
        x = y + r; r = x
        mlp = R.layer_mlp(W, i, x)
        trace.append({'x_in': x.copy(), 'attn': y.copy(), 'own_pre': own.copy(),
                      'own_h': own.astype(np.float16).astype(F).copy(), 'mlp': mlp.copy()})
        x = mlp
    hd = R.rms(x + r) * W['final_norm.weight']
    R.F = np.float32
    return trace, hd

class W32(R.Draft):
    pass
class BigW:
    __array_priority__ = 1000
    """Large BF16 matrix read in row chunks as float64 on demand (keeps verifier in 480 MiB)."""
    def __init__(self, w, name, r0=None, r1=None):
        self.w = w; self.name = name
        self.shape_full, self.off = w.info[name]
        assert len(self.shape_full) == 2
        self.R, self.K = self.shape_full
        self.r0 = 0 if r0 is None else r0
        self.r1 = self.R if r1 is None else r1
    def rows(self, a, b):
        R, K = self.R, self.K
        raw = np.frombuffer(self.w.map, "<u2", R * K, self.off)
        start = a * K; cnt = (b - a) * K
        out = np.empty(cnt, np.float32)
        step = 1 << 20
        for i in range(0, cnt, step):
            m = min(step, cnt - i)
            u = raw[start + i:start + i + m].astype(np.uint32)
            out[i:i + m] = (u << 16).view(np.float32)
        return out.reshape(b - a, K).astype(np.float64)
    def __getitem__(self, key):
        if not isinstance(key, slice): raise TypeError("BigW only row slices")
        a, b, st = key.indices(self.R - self.r0)
        assert st == 1
        return BigW(self.w, self.name, self.r0 + a, self.r0 + b)
    def __matmul__(self, other):
        x = np.asarray(other, np.float64)
        n = self.r1 - self.r0
        if x.ndim == 1:
            out = np.empty(n, np.float64)
            for a in range(self.r0, self.r1, 256):
                b = min(self.r1, a + 256)
                out[a - self.r0:b - self.r0] = self.rows(a, b) @ x
            return out
        out = np.empty((x.shape[0], n), np.float64)
        for a in range(self.r0, self.r1, 256):
            b = min(self.r1, a + 256)
            out[:, a - self.r0:b - self.r0] = x @ self.rows(a, b).T
        return out
    @property
    def T(self): return BigWT(self)

class BigWT:
    __array_priority__ = 1000
    def __init__(self, bw): self.bw = bw
    def __rmatmul__(self, other):
        x = np.asarray(other, np.float64)
        bw = self.bw
        n = bw.r1 - bw.r0
        if x.ndim == 1:
            out = np.empty(n, np.float64)
            for a in range(bw.r0, bw.r1, 256):
                b = min(bw.r1, a + 256)
                out[a - bw.r0:b - bw.r0] = x @ bw.rows(a, b).T
            return out
        out = np.empty((x.shape[0], n), np.float64)
        for a in range(bw.r0, bw.r1, 256):
            b = min(bw.r1, a + 256)
            out[:, a - bw.r0:b - bw.r0] = x @ bw.rows(a, b).T
        return out
    def __matmul__(self, other):
        raise TypeError("use BigW for left matmul")

class W64(R.Draft):
    BIG = 8_000_000   # > ~64 MB as float64: read in row chunks
    def __getitem__(self, name):
        shape, off = self.info[name]
        n = int(np.prod(shape))
        if n > self.BIG and len(shape) == 2:
            return BigW(self, name)
        raw = np.frombuffer(self.map, "<u2", n, off)
        out = np.empty(n, np.float64)
        step = 1 << 20
        for i in range(0, n, step):
            u = raw[i:i + step].astype(np.uint32)
            out[i:i + step] = (u << 16).view(np.float32).astype(np.float64)
        return out.reshape(shape)
class T32(R.Target):
    def embed(self, tok): return super().embed(tok).astype(np.float32)
    def output(self, lo, hi): return super().output(lo, hi).astype(np.float32)
class T64(R.Target):
    def embed(self, tok): return super().embed(tok).astype(np.float64)
    def output(self, lo, hi): return super().output(lo, hi).astype(np.float64)

def rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.sqrt(np.sum((a-b)**2) / max(np.sum(b*b), 1e-300)))

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else '/srv/dev-bulk/builds/hy41/draft/cases/short.dfin'
    pos, bonus, head, rope, pools, cache = load_dfin(path)
    hist = hist_halves(cache, pos)
    t32, h32 = run(np.float32, W32(), T32(), pos, bonus, head, hist)
    t64, h64 = run(np.float64, W64(), T64(), pos, bonus, head, hist)
    fixed = [a['own_h'] for a in t32]
    t64f, h64f = run(np.float64, W64(), T64(), pos, bonus, head, hist, fixed=fixed)
    print(f"case pos={pos} bonus={bonus} npools={len(pools)}")
    print(f"final hidden relL2 f32-vs-f64 = {rel(h32, h64):.3e}; f64-from-f32-stored-rows vs f32 = {rel(h32, h64f):.3e}")
    for i, (a, b) in enumerate(zip(t32, t64)):
        flips = int(np.sum(a['own_h'].astype(np.float16) != b['own_h'].astype(np.float16)))
        flipsf = int(np.sum(a['own_pre'].astype(np.float16) != b['own_pre'].astype(np.float16)))
        print(f"layer {i}: x_in {rel(a['x_in'], b['x_in']):.2e} attn {rel(a['attn'], b['attn']):.2e} "
              f"own_pre {rel(a['own_pre'], b['own_pre']):.2e} own_h {rel(a['own_h'], b['own_h']):.2e} "
              f"fp16flips {flipsf}/{a['own_pre'].size} mlp {rel(a['mlp'], b['mlp']):.2e}")
    # tokens using R.correct? compare argmax of final output for rows
    for lab, h in (('f32', h32), ('f64', h64)):
        W = 0
    print("note: own_h relL2 compares stored FP16 values after rounding; flips counts half differences f32 vs f64 pre-round")

if __name__ == '__main__':
    main()
