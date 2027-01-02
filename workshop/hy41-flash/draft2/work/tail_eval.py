#!/usr/bin/env python3
"""tail_eval.py   Which drafts does the parallel tail give? Parallel tail: the K best base logits of every slot; correction only for them; the previous
token of slot s+1 must be one of the C best base candidates of slot s (their embedding halves are computed together), else the draft ends there.
Compared with the exact serial chain on every anchor. Also: share of the accepted tokens inside a vocabulary prefix."""
import os, sys, numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft2/src/tools'); sys.dont_write_bytecode = True
import hy41_dfly_ref as R
EV = '/srv/dev-bulk/builds/hy41/draft2/ev'; w = R.Draft(); tgt = R.Target(); c = 'logit_correction.'; F = np.float32
hn, en, sc = w[c+'hidden_norm.weight'], w[c+'embed_norm.weight'], w[c+'slot_scale']; G, U, W = (w[c+k+'_proj.weight'] for k in ('gate', 'up', 'down')); O = w.raw(c+'out_proj.weight')
cw, cb = w['confidence_head.proj.weight'][0], w['confidence_head.proj.bias'][0]; D = R.D
def chain(z, K, C, S=3, vmax=None):
    n = len(z['anchors']); toks = np.full((n, S), -1); conf = np.zeros((n, S)); prev = z['bonus'].astype(int).copy(); alive = np.ones(n, bool)
    for s in range(S):
        h = z['hd'][:, s]; u = np.concatenate([R.rms(h)*hn, np.stack([R.rms(tgt.embed(int(t)))*en for t in np.maximum(prev, 0)])], 1)
        low = ((R.silu(u @ G.T)*(u @ U.T)) @ W.T)*sc[s]; ids = z['btop'][:, s, :K]; v = z['bval'][:, s, :K].copy()
        if vmax: v[ids >= vmax] = -np.inf
        for k in range(n): v[k] += R.bf16(O[ids[k]]) @ low[k]
        b = v.argmax(1); t = ids[np.arange(n), b]; toks[alive, s] = t[alive]; conf[alive, s] = (1/(1+np.exp(-(np.concatenate([h, low], 1) @ cw + cb))))[alive]
        alive &= b < C; prev = np.where(alive, t, -1)
    return toks, conf
if __name__ == '__main__':
    for t in sys.argv[1:] or ('en', 'code', 'tool'):
        p = f'{EV}/base7_{t}.npz'
        if not os.path.exists(p): continue
        z = dict(np.load(p)); tr = z['truth'][:, :3]; ex = z['tokens'][:, :3]; acc = lambda k: np.cumprod(k == tr, 1).sum(1).mean()
        print(f'{t}: {len(tr)} anchors; exact chain: accepted of 3 {acc(ex):.3f}; accepted tokens with id below N:', {N: round(float((tr[np.cumprod(ex == tr, 1) > 0] < N).mean()), 3) for N in (8192, 16384, 24576, 32768, 40320, 65536)})
        for K, C in ((64, 64), (64, 8), (64, 4), (64, 2), (32, 4), (16, 4), (8, 4), (8, 2)):
            k, cf = chain(z, K, C); np.savez(f'{EV}/par_{t}_{K}_{C}.npz', anchors=z['anchors'], truth=z['truth'], tokens=k, conf=cf)
            print(f'  K={K:2d} C={C:2d}: accepted {acc(k):.3f}; slots equal to the exact chain {(k == ex).mean(0).round(3)}')
