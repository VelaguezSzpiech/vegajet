#!/usr/bin/env python3
# pairocc.py   products of today's step alone, but with the registers and local memory of the mixing site (one launch has ONE size for all its groups)
import sys; sys.argv = sys.argv[:1]
from pairs import *
SV, SL = 116, 22308
for l, k in ((20, 'split_first2'), (20, 'q8_row1_nb8'), (20, 'q8s_one_l16'), (13, 'q8s_one_l8')):
    f, r, _, gx = trace(l, k, 'o'); t = T(f); o = f'layer {l} {k}: {gx} groups of {t.h[3]} waves, today {r["us"]:.2f} us'
    for v, n in ((SV, SL), (64, SL), (64, max(t.h[5], 8192))):
        w = min(10, 256//v)*4//t.h[3]; fit = min(w, 65536//max(n, 1))*60
        if not fit: o += f' | {v} registers {n} B: a group does not fit on a unit'; continue
        h = list(t.h); h[4], h[5] = v, n; write(P+'o.trc', h, t.ops, t.g); o += f' | {v} registers {n} B: {fit} fit, {play(P+"o.trc")["us"]:.2f} us'
    print(o, flush=True)
