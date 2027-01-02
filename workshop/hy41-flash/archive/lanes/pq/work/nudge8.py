"""nudge8.py TEXT ARM... : rule of 12-25: per text, largest logit difference <= 3 x the median of the largest differences of eight one-bit nudges (n1..n8)"""
import sys, numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/pq/src/tools'); import hy41_golden as g
O = '/srv/ai/work/hy41-pq/nudge/'; c = sys.argv[1]; B = g.read(f'{O}base/{c}.hyg')
def far(a):
    X = g.read(f'{O}{a}/{c}.hyg'); d = 0.; flips = []
    for k in B:
        if k[0] == 'logits': d = max(d, float(np.max(np.abs(X[k].astype(float)-B[k].astype(float)))))
        if k[0] == 'argmax' and int(X[k][0]) != int(B[k][0]): flips.append(k[-1])
    return d, flips
n = [far(f'n{i}') for i in range(1, 9)]; m = float(np.median([d for d, _ in n]))
print(c, 'eight nudges:', ' '.join(f'{d:.4g}' for d, _ in n), f'median {m:.4g}; best tokens changed', [f for _, f in n])
for a in sys.argv[2:]: d, f = far(a); print(f'{c} {a}: largest {d:.4g} = {d/m:.2f} x median, limit 3: {"PASS" if d <= 3*m and not f else "FAIL"}, best tokens changed at {f}')
