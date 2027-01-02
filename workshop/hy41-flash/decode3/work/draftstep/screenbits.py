#!/usr/bin/env python3
"""screenbits.py HID.npz   Rows left on the fullest card when the head screen has 7, 6 or 5 bits a weight, c exact (DERIVED, CPU)."""
import os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3'); sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft/src/tools'); import hy41_dfly_ref as R
z = np.load(sys.argv[1]); hs, low = z['hs'], z['low']; K = len(hs); w = R.Draft(); T = R.Target(); V = T.vocab; nh = np.linalg.norm(hs, axis=2)*1.0005
cut = [0, V//3//64*64, 2*(V//3//64*64), V]; B = (7, 6, 5); U = {b: np.empty((K, 3, V), np.float32) for b in B}; L = {b: np.empty((K, 3, V), np.float32) for b in B}
for v in range(0, V, 2048):
    e = min(v+2048, V); m = T.output(v, e); r = R.bf16(w.raw('logit_correction.out_proj.weight')[v:e])
    for b in B:
        n = 2**(b-1)-1; best = None
        for f in (1., .9, .8, .7) if b < 7 else (1.,):          # the scale with the smallest error of the row
            sc = np.abs(m).max(1)*f/n; q = np.clip(np.rint(m/sc[:, None]), -n-1, n)*sc[:, None]; er = np.linalg.norm(q-m, axis=1)
            if best is None: best, bq = er, q
            else: k = er < best; best[k] = er[k]; bq[k] = q[k]
        E = (best+4*3072*2.**-24*(np.linalg.norm(m, axis=1)+np.linalg.norm(bq, axis=1)))*1.0001
        for s in range(3): a = hs[:, s] @ bq.T+low[:, s] @ r.T; d = nh[:, s, None]*E; U[b][:, s, v:e] = a+d; L[b][:, s, v:e] = a-d
for b in B:
    for s in range(3):
        g = np.array([[(U[b][k, s, i:j] >= L[b][k, s, i:j].max()).sum() for i, j in zip(cut, cut[1:])] for k in range(K)]).max(1)
        print(f'{b} bits slot {s+1}: median {np.median(g):7.0f} p90 {np.percentile(g, 90):7.0f} max {g.max():7d}   half width {np.median(U[b][:, s]-L[b][:, s])/2:.2f}')
