#!/usr/bin/env python3
"""partok.py   tokens per second of the drafts in ev/NAME_%s.npz against the exact chain, each with its own draft time: partok.py US_EXACT NAME=US ..."""
import sys, numpy as np, policy as P
def one(ev, d, t, x):
    T = P.load(t, ev); T['tok'] = T['tok'][:, :3]; T['conf'] = T['conf'][:, :3]; r = P.run(T, P.cost('short', t), 1, d, t=x); return 1e6*r[0]/r[1]
E = '/srv/dev-bulk/builds/hy41/draft2/ev/'
for a in [f'base7={sys.argv[1]}']+sys.argv[2:]:
    n, d = a.split('='); v = [[one(E+(n+'_%s.npz' if '%s' not in n else n+'.npz'), float(d), t, x) for x in (.5, .6, .7, .8)] for t in ('en', 'code', 'tool')]
    print(f'{n:14s} draft {d:>5s} us | '+' | '.join(f'{t} '+'/'.join(f'{x:.1f}' for x in y) for t, y in zip(('en', 'code', 'tool'), v))+f' | mean {np.mean(v):.1f}')
