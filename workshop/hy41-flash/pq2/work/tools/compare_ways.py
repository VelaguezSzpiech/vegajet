"""compare_ways.py DUMPDIR REFDIR: split against whole matrices of the same job, and both against the verified decode dumps. Largest logit difference and best token per position."""
import os, sys, numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/pq2/src/tools'); import hy41_golden
rd = getattr(hy41_golden, 'read', None) or getattr(hy41_golden, 'load')
def table(a, b, what):
    bad = 0; rel = {}
    for k, v in a.items():
        if k not in b or v.size != b[k].size: continue
        w = b[k]
        if w.dtype == np.int32:
            if k[0] == 'argmax': same = int(v.ravel()[0]) == int(w.ravel()[0]); bad += not same; print(f'{what} position {k[2]:4d}: best token {int(v.ravel()[0])} {"equal" if same else "DIFFERS from " + str(int(w.ravel()[0]))}')
            elif sorted(v.ravel()) != sorted(w.ravel()): rel.setdefault(k[0] + ' other set', []).append(1.0)
            continue
        x, y = v.ravel().astype(np.float64), w.ravel().astype(np.float64); rel.setdefault(k[0], []).append(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30))
        if k[0] == 'logits': print(f'{what} position {k[2]:4d}: largest logit difference {np.abs(x - y).max():.3e}, relL2 {rel["logits"][-1]:.2e}')
    for n, r in sorted(rel.items()): print(f'{what} {n:24s} {len(r):4d} values, worst relL2 {max(r):.2e}')
    return bad if any(k[0] == 'argmax' for k in a) else 1
d, ref = sys.argv[1:3]; bad = 0; W, S = (rd(f'{d}/tool-{x}.hyg') for x in ('whole', 'split')); R = rd(f'{ref}/tool.hyg')
bad += table(S, W, 'split / whole'); bad += table(W, R, 'whole / decode'); bad += table(S, R, 'split / decode')
print('PASS' if not bad else 'FAIL', 'best tokens'); sys.exit(bad != 0)
