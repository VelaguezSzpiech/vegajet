#!/usr/bin/env python3
"""screen4.py HID.npz   Two ideas for the head of a draft slot, counted with real hidden values (DERIVED on the CPU, BF16 weights of the draft).
A  base logits from the high 4 bits of the int8 matrix, rows that may win read again.   B  c of a row only where |low| |r| lets it win."""
import os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3'); sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft/src/tools'); import hy41_dfly_ref as R
z = np.load(sys.argv[1]); hs, low = z['hs'], z['low']; K = len(hs); w = R.Draft(); T = R.Target(); V = T.vocab
nh = np.linalg.norm(hs, axis=2)*1.0005; nl = np.linalg.norm(low, axis=2)
cut = [0, V//3//64*64, 2*(V//3//64*64), V]
out = {k: np.empty((K, 3, V), np.float32) for k in ('u8', 'l8', 'u4', 'l4', 'ub', 'lb', 's8', 'x')}
up = lambda m, q: (np.linalg.norm(q-m, axis=1)+4*3072*2.**-24*(np.linalg.norm(m, axis=1)+np.linalg.norm(q, axis=1)))*1.0001
for v in range(0, V, 2048):
    e = min(v+2048, V); m = T.output(v, e); r = R.bf16(w.raw('logit_correction.out_proj.weight')[v:e]); nr = np.linalg.norm(r, axis=1)*1.0001
    sc = np.abs(m).max(1)/127; q = np.rint(m/sc[:, None]); hi = np.floor((q+8)/16)*16
    q8 = q*sc[:, None]; q4 = hi*sc[:, None]; k4 = np.einsum('ij,ij->i', q4, m)/np.maximum(np.einsum('ij,ij->i', q4, q4), 1e-30); q4 *= k4[:, None]   # best scale of the row
    e8, e4 = up(m, q8), up(m, q4)
    for s in range(3):
        c = low[:, s] @ r.T; a8 = hs[:, s] @ q8.T; a4 = hs[:, s] @ q4.T; w8, w4, wc = nh[:, s, None]*e8, nh[:, s, None]*e4, nl[:, s, None]*nr
        for k, x in (('u8', a8+c+w8), ('l8', a8+c-w8), ('u4', a4+c+w4), ('l4', a4+c-w4), ('ub', a8+w8+wc), ('lb', a8-w8-wc), ('x', hs[:, s] @ m.T+c)): out[k][:, s, v:e] = x
def show(n, u, l, own):
    for s in range(3):
        g = np.array([[(u[k, s, a:b] >= (l[k, s, a:b].max() if own else l[k, s].max())).sum() for a, b in zip(cut, cut[1:])] for k in range(K)]).max(1)
        print(f'{n:34s} slot {s+1} rows of the fullest card: median {np.median(g):8.0f} p90 {np.percentile(g, 90):8.0f} max {g.max():8d}')
best = np.stack([out['x']]*1)[0]
for n, u, l in (('int8 with c (today)', 'u8', 'l8'), ('4 bits with c', 'u4', 'l4'), ('int8, c only bounded', 'ub', 'lb')):
    show(n, out[u], out[l], True)
# lower bound from the exact score of the row with the largest base value of the card
t = np.empty((K, 3, V), np.float32)
for a, b in zip(cut, cut[1:]):
    i = out['ub'][:, :, a:b].argmax(2)+a; t[:, :, a:b] = np.take_along_axis(out['l8'], i[:, :, None], 2)
show('B with one exact row first', out['ub'], t, True)
t4 = np.empty_like(t)
for a, b in zip(cut, cut[1:]):
    i = out['u4'][:, :, a:b].argmax(2)+a; t4[:, :, a:b] = np.take_along_axis(out['x'], i[:, :, None], 2)
show('A with one exact row first', out['u4'], t4, True)
print('half widths: int8', np.median(out['u8']-out['l8'])/2, '4 bit', np.median(out['u4']-out['l4'])/2, 'c bound', np.median(out['ub']-out['lb'])/2, '| best score median', np.median(out['x'].max(2)), 'spread of scores', np.median(out['x'].std(2)))
