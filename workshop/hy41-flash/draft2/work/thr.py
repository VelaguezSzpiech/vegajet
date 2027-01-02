#!/usr/bin/env python3
"""thr.py DRAFT_US [CASE] [EV]   Threshold chosen on two texts, judged on the third; rules: product >= t, fixed length, stop where a further row does not pay (calibrated), and k<=4."""
import sys, numpy as np
import policy as P
d = float(sys.argv[1]); case = sys.argv[2] if len(sys.argv) > 2 else 'short'; ev = sys.argv[3] if len(sys.argv) > 3 else '/srv/dev-bulk/builds/hy41/draft2/ev/base7_%s.npz'
T = {t: P.load(t, ev) for t in ('en', 'code', 'tool')}; C = {t: P.cost(case, t) for t in T}
def rounds(t, L, i=1):                                   # L[j] = drafts used at anchor j
    A, tr, tk = T[t]['A'], T[t]['truth'], T[t]['tok']; at = {int(a): j for j, a in enumerate(A)}; ok = np.cumprod(tk[:, :3] == tr[:, :3], 1); N = us = 0
    for o in range(8):
        a = int(A[0])+o
        while a <= A[-1]:
            if a not in at: a += 1; continue
            j = at[a]; n = int(ok[j, :L[j]].sum()); N += n+1; us += d+C[t][L[j]+1][i]; a += n+1
    return N, us
def prod(t, x): return (np.cumprod(T[t]['conf'][:, :3], 1) >= x).sum(1)
def fit(ts):                                             # P(all accepted up to s | product of confidences) by a logistic curve per slot, from the training texts
    w = []
    for s in range(3):
        q = np.concatenate([np.cumprod(T[t]['conf'][:, :3], 1)[:, s] for t in ts]); y = np.concatenate([np.cumprod(T[t]['tok'][:, :3] == T[t]['truth'][:, :3], 1)[:, s] for t in ts])
        X = np.stack([np.log(np.clip(q, 1e-4, 1-1e-4)/(1-np.clip(q, 1e-4, 1-1e-4))), np.ones_like(q)], 1); b = np.array([.5, 0.])
        for _ in range(60):
            p = 1/(1+np.exp(-X@b)); H = X.T@(X*(p*(1-p))[:, None])+1e-3*np.eye(2); b += np.linalg.solve(H, X.T@(y-p)-1e-3*b)
        w.append(b)
    return w
def marg(t, w, rate):                                    # take row s+1 while its expected token is worth more than its time at the rate of the whole
    q = np.cumprod(T[t]['conf'][:, :3], 1); q = np.clip(q, 1e-4, 1-1e-4); X = np.log(q/(1-q)); p = np.stack([1/(1+np.exp(-(X[:, s]*w[s][0]+w[s][1]))) for s in range(3)], 1)
    c = C[t]; c = [c[k][1] for k in (1, 2, 3, 4)]; best = np.zeros(len(p), int); val = np.zeros(len(p)); acc = np.zeros(len(p))
    for s in range(3): acc = acc+p[:, s]-rate*(c[s+1]-c[s]); better = acc > val; best[better] = s+1; val[better] = acc[better]
    return best
r = lambda x: 1e6*x[0]/x[1]
base = 1e6/P.FC._L.BASE[case]
for t in T:
    o = [x for x in T if x != t]; g = [round(.3+.05*i, 2) for i in range(14)]
    b = max(g, key=lambda x: sum(r(rounds(y, prod(y, x))) for y in o)); w = fit(o); rate = 160e-6
    for _ in range(4): rate = np.mean([r(rounds(y, marg(y, w, rate))) for y in o])/1e6
    m = marg(t, w, rate); full = {x: r(rounds(t, prod(t, x))) for x in g}; bb = max(full, key=full.get)
    v = [r(rounds(t, prod(t, b), i)) for i in range(3)]; u = [r(rounds(t, m, i)) for i in range(3)]
    print(f'{t:5s} plain {base:.0f} | threshold {b} from the others: {v[1]:.1f} ({v[0]:.0f}/{v[2]:.0f}) {100*(v[1]/base-1):+.0f} % | calibrated rule: {u[1]:.1f} ({u[0]:.0f}/{u[2]:.0f}) mean rows {1+m.mean():.2f} | best threshold there {bb}: {full[bb]:.1f} | fixed 1/2/3 drafts ' + '/'.join(f'{r(rounds(t, np.full(len(m), k))):.0f}' for k in (1, 2, 3)))
