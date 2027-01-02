#!/usr/bin/env python3
"""sim.py   What second candidates, longer drafts and an own-history rule would bring (hy41 drafts). Acceptance DERIVED from the CPU drafter (dump.py, Q8_0 weights) on recorded texts;
rounds are played from 8 starts per text; every rule and every fit is learnt on the OTHER three texts. tok/s = tokens / (C(rows) + draft step)."""
import sys, heapq; sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/ffn/work/verify'); sys.argv = ['x']
import policy as PO
N = ('en', 'code', 'tool', 'de'); C4 = {1: 7.8, 2: 10.3, 3: 12.7, 4: 15.05}; DR = 1.45
lg = lambda p: np.log(np.clip(p, .003, .997)/(1-np.clip(p, .003, .997)))
class X: pass
def load():
    T = {}
    for n in N:
        z = [np.load(f'{n}-{p}.npz') for p in (0, 1)]; z = {k: np.concatenate([q[k] for q in z]) for k in z[0].files}; g = z['anchors'] >= PO.SRC[n][1]-1; x = X(); x.name = n
        x.A = z['anchors'][g]; x.ids = z['ids'][g]; x.lp = z['lp'][g]; x.conf = z['conf'][g]; x.tr = z['truth'][g]; T[n] = x
        assert list(x.A) == list(range(x.A[0], x.A[-1]+1))
    return T
T = load()
def feat(conf, lp, j, t): return [1., lg(conf), lg(np.exp(lp[0]))] if j == 0 else [1., float(j == 2), float(j == 3), lg(np.exp(lp[j])), lg(conf), lg(np.exp(lp[0]))]
def lr(F, Y, pr):
    F = np.array(F); Y = np.array(Y, float); w = np.array(pr)
    for _ in range(40): p = 1/(1+np.exp(-F@w)); w = w+.7*np.linalg.solve((F.T*(p*(1-p)))@F+np.eye(len(w)), F.T@(Y-p)-(w-pr))
    return w
def fit(tr, S=7):                                       # chance of a token to be right when all before it are right
    F = ([], []); Y = ([], [])
    for x in tr:
        for a in range(len(x.A)):
            for t in range(S):
                for j in range(4): F[j > 0].append(feat(x.conf[a, t, 0], x.lp[a, t, 0], j, t)); Y[j > 0].append(x.ids[a, t, 0, j] == x.tr[a, t])
                if x.ids[a, t, 0, 0] != x.tr[a, t]: break
    return lr(F[0], Y[0], [0., .5, .5]), lr(F[1], Y[1], [0., 0., 0., 1., 0., 0.])
def probs(x, w):                                        # K,7,10,4
    lp = np.where(np.isfinite(x.lp), x.lp, -20); c = np.repeat(lg(x.conf)[..., None], 4, -1); l0 = np.repeat(lg(np.exp(lp[..., :1])), 4, -1); l = lg(np.exp(lp)); p = np.empty(l.shape)
    s = lambda v: 1/(1+np.exp(-v))
    p[..., 0] = s(w[0][0]+w[0][1]*c[..., 0]+w[0][2]*l0[..., 0])
    for j in 1, 2, 3: p[..., j] = s(w[1][0]+w[1][1]*(j == 2)+w[1][2]*(j == 3)+w[1][3]*l[..., j]+w[1][4]*c[..., j]+w[1][5]*l0[..., j])
    return p
def child(P, j): return 0 if P == 0 and j == 0 else j if P == 0 else P+3 if j == 0 and P <= 6 else None
def right(x, a, P, t, j): return x.ids[a, t, P, j] == x.tr[a, t]
def grow(x, p, a, kmax, S, tree):
    """the kmax-1 most probable nodes in order; tree 0 chain, 1 second choices only as leaves, 2 with what follows them. returns cumulative expected and real accepted tokens"""
    h = [(-p[a, 0, 0, j], 0, 0, j, True) for j in range(4 if tree else 1)]; heapq.heapify(h); e = [0.]; r = [0]; sh = []
    while h and len(e) < kmax:
        q, t, P, j, ok = heapq.heappop(h); ok = ok and bool(right(x, a, P, t, j)); e.append(e[-1]-q); r.append(r[-1]+ok); sh.append((t, P, j))
        n = child(P, j)
        if t+1 < S and n is not None and not (tree < 2 and j > 0):
            for m in range(4 if tree else 1): heapq.heappush(h, (q*p[a, t+1, n, m], t+1, n, m, ok))
    return np.array(e), np.array(r), sh
def play(x, got, rows, C, dr, off=8):                   # got[a], rows[a]
    tok = ms = 0.; rec = []; c = np.array([0]+[C[k] for k in sorted(C)])
    for o in range(off):
        a = o
        while a < len(x.A): g = got[a]; tok += g+1; ms += dr+c[rows[a]]; rec.append((a, g, rows[a])); a += g+1
    return 1e3*tok/ms, rec
def fixed(x, th, S=3, kmax=4, C=C4, dr=DR):
    c = np.cumprod(x.conf[:, :S, 0], 1); L = np.minimum((c >= th).sum(1), kmax-1); ok = np.cumprod(x.ids[:, :S, 0, 0] == x.tr[:, :S], 1); ok = np.concatenate([np.zeros((len(ok), 1), int), np.cumsum(ok, 1)], 1)
    return play(x, ok[np.arange(len(L)), L], L+1, C, dr)
def learnt(n, C, dr, S, tree, only=None):
    """rows of a round = argmax expected tokens - rate * C(rows); fit and rate from the other texts"""
    tr = [T[o] for o in N if o != n]; w = fit(tr); kmax = max(C); c = np.array([C[k] for k in range(1, kmax+1)]); G = {}
    for x in tr+[T[n]]: p = probs(x, w); G[x.name] = [grow(x, p, a, kmax, S, tree) for a in range(len(x.A))]
    def go(x, lam): R = np.array([(g[0]-lam*c[:len(g[0])]).argmax() for g in G[x.name]]); return play(x, [g[1][r] for g, r in zip(G[x.name], R)], R+1, C, dr)
    rate = lambda l: len(tr)/sum(1/go(x, l)[0] for x in tr)
    lam = max(np.linspace(.04, .24, 41), key=rate); return go(T[n], lam)+(lam, G)
hm = lambda v: len(v)/sum(1/x for x in v)
def row(name, v, base=None): print(f'| {name} | '+' | '.join(f'{q[0]:.1f}'+(f' ({100*(q[0]/b[0]-1):+.1f} %)' if base else '') for q, b in zip(v, base or v))+f' | {hm([q[0] for q in v]):.1f} |', flush=True)
def head(t): print('\n'+t+'\n| rule | '+' | '.join(N)+' | mean |\n|'+'---|'*6)
if __name__ == '__main__':
    print('check of the drafter against accept-draft_*.npz (BF16 recording): share of equal first choices, slots 1-3')
    for n in N:
        z = np.load(f'/srv/dev/projects/hy41-flash/ffn/work/verify/accept-draft_{n}.npz'); m = {a: i for i, a in enumerate(z['anchors'])}; q = [(i, m[a]) for i, a in enumerate(T[n].A) if a in m]
        i, k = map(list, zip(*q)); print(n, len(i), np.round((T[n].ids[i][:, :3, 0, 0] == z['tokens'][k][:, :3]).mean(0), 3))
    print('\nHow often is a choice right when all tokens before are right\n| text | slot | cases | 1st | 2nd | 3rd | 4th | 2nd right when 1st wrong | 3rd | 4th | next slot also right after a right 2nd |\n|'+'---|'*11)
    for n in N:
        x = T[n]; ok = np.ones(len(x.A), bool)
        for t in range(3):
            r = x.ids[:, t, 0, :] == x.tr[:, t, None]; c = r[ok].mean(0); wr = ok & ~r[:, 0]; w = r[wr].mean(0); s = wr & r[:, 1]; nx = (x.ids[s, t+1, 1, 0] == x.tr[s, t+1]).mean() if s.any() else np.nan
            print(f'| {n} | {t+1} | {ok.sum()} | {c[0]:.2f} | {c[1]:.2f} | {c[2]:.2f} | {c[3]:.2f} | {w[1]:.2f} of {wr.sum()} | {w[2]:.2f} | {w[3]:.2f} | {nx:.2f} of {s.sum()} |'); ok &= r[:, 0]
    F = {n: fixed(T[n], .8) for n in N}; base = [F[n] for n in N]
    head('Question 1: C(1..4) = 7.8 / 10.3 / 12.7 / 15.05, draft step 1.45 ms, 3 slots'); row('fixed 0.80, chain', base)
    res = {}
    for tree, name in enumerate(('learnt rule, chain only', 'learnt rule, second choices as leaves', 'learnt rule, second choices and what follows')):
        res[tree] = [learnt(n, C4, DR, 3, tree) for n in N]; row(name, res[tree], base)
    row('leaves against the learnt chain', res[1], res[0]); row('full tree against the learnt chain', res[2], res[0])
    # best possible: knows the truth, takes the cheapest rows
    def oracle(x, S, tree, C=C4, dr=DR):
        kmax = max(C); got = []
        for a in range(len(x.A)):
            P = 0; d = 0
            for t in range(min(S, kmax-1)):
                j = [j for j in range(4 if tree else 1) if right(x, a, P, t, j)] if P is not None else []
                if not j: break
                d += 1
                if tree == 1 and j[0] > 0: break
                P = child(P, j[0])
            got.append(d)
        return play(x, got, np.array(got)+1, C, dr)
    row('best possible, chain (knows the truth)', [oracle(T[n], 3, 0) for n in N], base); row('best possible, tree', [oracle(T[n], 3, 2) for n in N], base)
    for tree in 0, 1, 2:
        for n, q in zip(N, res[tree]): r = np.array(q[1]); print(f'  tree {tree} {n}: rate {q[2]:.3f}/ms accepted {r[:,1].mean():.2f} rows 1-4 {np.bincount(r[:,2],minlength=5)[1:]/len(r)}'.replace('\n', ' '))
    r = {n: np.array(F[n][1]) for n in N}; print('  fixed '+'; '.join(f'{n}: accepted {q[:,1].mean():.2f} rows {np.round(np.bincount(q[:,2],minlength=5)[1:]/len(q),2)}' for n, q in r.items()))
    # sampling error: 400 redraws of blocks of 16 anchors, paired
    rng = np.random.default_rng(1); c = np.array([0]+[C4[k] for k in (1, 2, 3, 4)])
    def boot(u, v, n):
        K = len(T[n].A)//16+1; M = np.zeros((2, K, 2))
        for q, rec in enumerate((u, v)):
            for a, g, k in rec: M[q, a//16] += (g+1, DR+c[k])
        o = [];
        for _ in range(400): i = rng.integers(0, K, K); s = M[:, i].sum(1); o.append((s[0, 0]/s[0, 1])/(s[1, 0]/s[1, 1])-1)
        return np.percentile(o, [10, 90])*100
    print('80 % range, full tree against fixed 0.80: ', {n: np.round(boot(res[2][i][1], F[n][1], n), 1).tolist() for i, n in enumerate(N)}, ' against learnt chain:', {n: np.round(boot(res[2][i][1], res[0][i][1], n), 1).tolist() for i, n in enumerate(N)})
    for note, st, ds in (('rows 5 to 8 at +2.35 ms each (as row 4 today), draft step +0.10 ms per slot over 3', 2.35, .10), ('rows 5 to 8 at +1.6 ms each', 1.6, .10), ('ALL extra rows at +1.6 ms (C(4) = 12.6)', None, .10)):
        C = dict(C4) if st else {k: 7.8+1.6*(k-1) for k in (1, 2, 3, 4)}; C.update({k: C[4]+(st or 1.6)*(k-4) for k in (5, 6, 7, 8)}); head('Question 2 (ESTIMATE): '+note)
        c3 = {k: C[k] for k in (1, 2, 3, 4)}; b = [fixed(T[n], .8, 3, 4, c3, DR) for n in N]; row('fixed 0.80, 3 slots', b); row('learnt chain, 3 slots', [learnt(n, c3, DR, 3, 0) for n in N], b); row('full tree, 3 slots, up to 4 rows', [learnt(n, c3, DR, 3, 2) for n in N], b)
        for S in 4, 5, 6:
            c = {k: C[k] for k in range(1, S+2)}; d = DR+ds*(S-3); row(f'fixed 0.80, {S} slots', [fixed(T[n], .8, S, S+1, c, d) for n in N], b); row(f'learnt chain, {S} slots', [learnt(n, c, d, S, 0) for n in N], b); row(f'full tree, {S} slots', [learnt(n, c, d, S, 2) for n in N], b)
    head('Question 3: own history, 3 slots, chain'); row('fixed 0.80', base)
    def hist(n, prior, mode, xs=None, lam=None):
        """shift s of the log odds, learnt while the text runs (only checked drafts count); mode 'rate' also takes the text's own rate"""
        w = fit([T[o] for o in N if o != n]); x = T[n] if xs is None else xs; p = probs(x, w)[:, :3, 0, 0]; c = np.array([C4[k] for k in (1, 2, 3, 4)]); ok = np.cumprod(x.ids[:, :3, 0, 0] == x.tr[:, :3], 1); tok = ms = 0; tt = tm = 0
        for o in range(8):
            a = o; H = []; s = 0.; tt = 40*lam*10; tm = 400.
            while a < len(x.A):
                l = lg(p[a])+s; q = np.cumprod(1/(1+np.exp(-l))); L = int((np.concatenate([[0], np.cumsum(q)])-(tt/tm if mode else lam)*c).argmax()); g = int(ok[a, :L].sum()); tok += g+1; ms += DR+c[L]; tt += g+1; tm += DR+c[L]
                for i in range(min(L, g+1)): H.append((lg(p[a, i]), float(i < g)))
                if H:
                    h = np.array(H[-120:])
                    for _ in range(4): v = 1/(1+np.exp(-h[:, 0]-s)); s += ((h[:, 1]-v).sum()-prior*s)/((v*(1-v)).sum()+prior)
                a += g+1
        return 1e3*tok/ms, None
    row('learnt chain (no history)', res[0], base)
    for pr in 2, 8, 30:
        for mode in 0, 1: row(f'own shift of the odds, prior {pr}'+(', own rate' if mode else ''), [hist(n, pr, mode, None, res[0][i][2]) for i, n in enumerate(N)], base)
    TH = [.4, .5, .6, .7, .75, .8, .85, .9, .95]
    row('best fixed limit per text (looked up afterwards, upper bound)', [max((fixed(T[n], t) for t in TH), key=lambda q: q[0]) for n in N], base)
    def own(x, w0):                                     # limit with the best result on this text's own past rounds, counterfactual only where checked: score each limit on past anchors
        got = {}; ok = np.cumprod(x.ids[:, :3, 0, 0] == x.tr[:, :3], 1); cc = np.array([C4[k] for k in (1, 2, 3, 4)]); cp = np.cumprod(x.conf[:, :3, 0], 1); tok = ms = 0
        for o in range(8):
            a = o; s = {t: [w0*(.16+(.004 if t == .8 else 0)), w0] for t in TH}
            while a < len(x.A):
                t = max(TH, key=lambda t: s[t][0]/s[t][1]); L = int((cp[a] >= t).sum()); g = int(ok[a, :L].sum()); tok += g+1; ms += DR+cc[L]
                for u in TH:                            # deeper than checked is unknown: counted as the confidence says
                    M = int((cp[a] >= u).sum()); e = min(g, M) if g < L or M <= L else g+(cp[a, L:M]/(cp[a, L-1] if L else 1)).sum(); s[u][0] += e+1; s[u][1] += DR+cc[M]
                a += g+1
        return 1e3*tok/ms, None
    for w0 in 100, 400, 1600: row(f'limit with the best own past, weight of the start {w0} ms', [own(T[n], w0) for n in N], base)
