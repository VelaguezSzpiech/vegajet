"""fit_products.py CARDLOG...: which quantity explains the measured time of the dense products? Non-negative least squares on relative error, each case left out once.
Base arm: one wave = 64 rows x 32 tokens x one chunk. Two-row arm: 128 rows x 16 tokens x one chunk."""
import re, sys, itertools, numpy as np
from scipy.optimize import nnls
P = []
for f in sys.argv[1:]:
    N = 0
    for l in open(f):
        if m := re.match(r'card \S+, (\d+) rows', l): N = int(m[1])
        if m := re.match(r'PASS (\S+(?: \S+)?)\s+(\d+) x\s+(\d+) chunk (\d+):.*base\s+([\d.]+) us.*two rows\s+([\d.]+) us', l):
            P.append((m[1].strip(), N, *map(int, m.group(2, 3, 4)), float(m[5]), float(m[6])))
names = ['fixed', 'arithmetic', 'weight reads', 'scratch', 'x lines', 'waves', 'join length', 'x bytes once', 'weights once']
X, y, lab = [], [], []
for n, N, R, C, ch, b, t in P:
    G, K = N // 32, -(-C // ch)
    for arm, T in ((0, b), (1, t)):
        w = G * K * (R // 64 if not arm else 2 * -(-R // 128))
        X.append([1, R * C * N / 6.624e6, R * C * 1.0625 * G * (1 + arm) / 1e6, R * G * K * 128 / 1e6, w * ch * (2 - arm) * 64 / 1e6, w / 1000, K, C * N * 4 / 1e6, R * C * 1.0625 / 1e6]); y.append(T); lab.append((n, N, 'two' if arm else 'base', K))
X, y = np.array(X), np.array(y)
def fit(S, idx):
    A = X[idx][:, S] / y[idx][:, None]; c, _ = nnls(A, np.ones(len(idx))); return c
allr = np.arange(len(y)); res = []
for k in range(2, 6):
    for S in itertools.combinations(range(len(names)), k):
        e = [abs(X[i, list(S)] @ fit(list(S), np.delete(allr, i)) / y[i] - 1) for i in allr]; res.append((np.mean(e), max(e), S))
res.sort()
for e, m, S in res[:8]: print(f'{e:.3f} max {m:.2f}', ', '.join(f'{names[s]} {c:.3g}' for s, c in zip(S, fit(list(S), allr))))
S = list(res[0][2]); c = fit(S, allr)
for i in allr: print(f'{lab[i][0]:22s} {lab[i][1]:4d} {lab[i][2]:5s} K={lab[i][3]:3d} measured {y[i]:7.1f} model {X[i, S] @ c:7.1f}')
