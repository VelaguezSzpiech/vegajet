#!/usr/bin/env python3
"""sim2.py   Direct second-candidate rules, how sure the numbers are, and how often a second choice is worth its row (see sim.py)."""
import itertools
from sim import *
W = {n: fit([T[o] for o in N if o != n]) for n in N}; PR = {n: probs(T[n], W[n]) for n in N}
print('Calibration (fit on the other texts), nodes with all tokens before right, slots 1-3: predicted / found (cases)')
for j, nm in ((0, 'first choice'), (1, 'second choice')):
    P = []; Y = []
    for n in N:
        x = T[n]; ok = np.ones(len(x.A), bool)
        for t in range(3): P += list(PR[n][ok, t, 0, j]); Y += list(x.ids[ok, t, 0, j] == x.tr[ok, t]); ok &= x.ids[:, t, 0, 0] == x.tr[:, t]
    P = np.array(P); Y = np.array(Y); print(nm, ' '.join(f'{P[m].mean():.2f}/{Y[m].mean():.2f}({m.sum()})' for lo, hi in zip((0, .05, .1, .2, .3, .4, .6, .8), (.05, .1, .2, .3, .4, .6, .8, 1.01)) for m in [(P >= lo) & (P < hi)] if m.any()))
    if j: print(f'share of second choices with a predicted chance of 0.40 or more: {np.mean(P >= .4):.3f}; 0.30: {np.mean(P >= .3):.3f}; of all right second choices, share with 0.40 or more {np.mean(P[Y] >= .4):.2f}, 0.30 {np.mean(P[Y] >= .3):.2f}')
print('raw product of confidences against found, slots 1-3:', end=' ')
q = np.concatenate([np.cumprod(T[n].conf[:, :3, 0], 1).ravel() for n in N]); y = np.concatenate([np.cumprod(T[n].ids[:, :3, 0, 0] == T[n].tr[:, :3], 1).ravel() for n in N])
print(' '.join(f'{lo:.1f}-{lo+.1:.1f}: {y[m].mean():.2f}({m.sum()})' for lo in np.arange(.2, 1, .1) for m in [(q >= lo) & (q < lo+.1+1e-9)]))
RW = {}
def direct(x, th, u, C=C4, dr=DR):
    """chain by the limit th as today; then, while rows are left, the best second choice at a slot of the chain or right behind it, if P(chain before it) * exp(logprob) is u or more"""
    got = []; rows = []; c = np.cumprod(x.conf[:, :3, 0], 1); p2 = np.exp(x.lp[:, :3, 0, 1]); hit = x.ids[:, :3, 0, 0] == x.tr[:, :3]; h2 = x.ids[:, :3, 0, 1] == x.tr[:, :3]
    for a in range(len(x.A)):
        L = int((c[a] >= th).sum()); v = [(p2[a, t]*(c[a, t-1] if t else 1), t) for t in range(min(L+1, 3))]; s = [t for q, t in sorted(v, reverse=True) if q >= u][:3-L]
        g = 0
        while g < L and hit[a, g]: g += 1
        if g in s and h2[a, g]: g += 1
        got.append(g); rows.append(1+L+len(s))
    return play(x, np.array(got), np.array(rows), C, dr)
TH = (.5, .6, .7, .75, .8, .85, .9, .95); U = (.1, .15, .2, .25, .3, .35, .4, .45, 9)
R = {(n, t, u): direct(T[n], t, u) for n in N for t in TH for u in U}; base = [fixed(T[n], .8) for n in N]; assert all(abs(R[n, .8, 9][0]-b[0]) < 1e-9 for n, b in zip(N, base))
head('Direct rules, 3 slots, leaves'); row('fixed 0.80', base)
for u in U[:-1]: row(f'fixed 0.80 + second choice at {u} or more', [R[n, .8, u] for n in N], base)
def cv(keys): return [(lambda k: R[(n,)+k]+(k,))(max(keys, key=lambda k: hm([R[(o,)+k][0] for o in N if o != n]))) for n in N]
a = cv([(.8, u) for u in U]); b = cv([(t, u) for t in TH for u in U]); c = cv([(t, 9) for t in TH])
row('0.80, limit for second choices chosen on other texts', a, base); row('both limits chosen on other texts', b, base); row('chain limit chosen on other texts', c, base); print([q[2] for q in a], [q[2] for q in b], [q[2] for q in c])
row('both limits looked up afterwards (upper bound)', [max((R[n, t, u] for t in TH for u in U), key=lambda q: q[0]) for n in N], base)
# bootstrap of direct rule
def boot(u, v, n):
    rng = np.random.default_rng(1); c = np.array([0]+[C4[k] for k in (1, 2, 3, 4)]); K = len(T[n].A)//16+1; M = np.zeros((2, K, 2))
    for q, rec in enumerate((u, v)):
        for aa, g, k in rec: M[q, aa//16] += (g+1, DR+c[k])
    o = []
    for _ in range(1000): i = rng.integers(0, K, K); s = M[:, i].sum(1); o.append(100*((s[0, 0]/s[0, 1])/(s[1, 0]/s[1, 1])-1))
    return np.round(np.percentile(o, [2.5, 97.5]), 1).tolist()
print('95 % range against fixed 0.80, both limits from other texts:', {n: boot(b[i][1], base[i][1], n) for i, n in enumerate(N)}, '; upper bound:', {n: boot(max((R[n, t, u] for t in TH for u in U), key=lambda q: q[0])[1], base[i][1], n) for i, n in enumerate(N)})
print('\nTime of a round (check + draft step) that gives 250 tok/s at the tokens per round of fixed 0.80:', {n: round(np.mean([r[1]+1 for r in q[1]])*4, 2) for n, q in zip(N, base)}, 'ms; now', {n: round(np.mean([DR+C4[r[2]] for r in q[1]]), 2) for n, q in zip(N, base)})
print('tokens per round at this time for 250 tok/s:', {n: round(np.mean([DR+C4[r[2]] for r in q[1]])/4, 2) for n, q in zip(N, base)}, 'now', {n: round(np.mean([r[1]+1 for r in q[1]]), 2) for n, q in zip(N, base)})
# how much a smaller C(1) and cheaper rows bring at fixed limits, best limit from other texts
head('C(k) = c1 + m (k-1), draft step 1.45, chain, limit from the other texts (ESTIMATE); full tree not better')
for c1, m in ((7.8, 2.4), (7.8, 1.6), (7.8, 1.0), (6.5, 2.4), (6.5, 1.6), (6.5, 1.0), (5.5, 1.6), (5.5, 1.0)):
    C = {k: c1+m*(k-1) for k in (1, 2, 3, 4)}; Z = {(n, t, u): direct(T[n], t, u, C) for n in N for t in TH[:-1] for u in U}
    for nm, us in (('chain', (9,)), ('chain + second choices', U)): row(f'c1 {c1} m {m} C(4) {C[4]:.1f}, {nm}', [Z[(n,)+max(((t, u) for t in TH[:-1] for u in us), key=lambda k: hm([Z[(o,)+k][0] for o in N if o != n]))] for n in N])
