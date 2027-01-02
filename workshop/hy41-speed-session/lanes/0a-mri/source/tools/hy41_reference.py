#!/usr/bin/env python3
"""hy41_reference.py GOLDENDIR NAME=DUMPDIR [NAME=DUMPDIR ...]: rule of 2026-12-25, point 3. Logits of the short cases (en, de, code, tool; every dumped position)
of each arm against the CPU reference: greedy tokens, geometric mean and median relL2, ratio to the first arm."""
import os, sys
import numpy as np
sys.argv, args = ['x'], sys.argv[1:]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hy41_logits.py')).read().split('a, ba = read')[0])
ref = {c: read(f'{args[0]}/{c}.hyg') for c in ('en', 'de', 'code', 'tool')}; base = None
for a in args[1:]:
    name, d = a.split('='); e, same, n = [], 0, 0
    for c, (g, gb) in ref.items():
        x, xb = read(f'{d}/{c}.hyg')
        for p in sorted(set(g) & set(x)):
            r, y = g[p].astype('f8'), x[p].astype('f8'); e.append(np.linalg.norm(r - y) / np.linalg.norm(r)); same += gb[p] == xb[p]; n += 1
    e = np.array(e); m = np.exp(np.log(e).mean()); base = base or m
    print(f'{name}: {n} positions, same best token {same}, relL2 to the reference: geometric mean {m:.3e} median {np.median(e):.3e} max {e.max():.3e}, ratio to the first arm {m / base:.2f}')
