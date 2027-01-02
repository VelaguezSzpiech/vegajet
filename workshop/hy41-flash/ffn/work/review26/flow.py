"""flow.py ATTSMALL BUNDLE   who wrote what a launch reads: must be the same in both ways; and no launch whose own write areas overlap each other or its reads, beyond those of attsmall"""
import sys, collections
def load(f):
    L = collections.defaultdict(list)
    for l in open(f):
        h, t = l.split('|', 1); q = h.split(); pos, c = int(q[1]), int(q[2]); layer = int(q[4]); k = q[-1]; what = t.rsplit(' ', 1)[0]
        ex = [] if q[8] == '-' else [(e[0], *map(int, e[1:].split(':'))) for e in q[8].split(',')]
        L[pos, c].append((layer, what, k, ex))
    return L
J = {'dense gate': 'dense gate+up', 'dense up': 'dense gate+up'}
def flow(L):
    out = {}; own = collections.Counter()
    for key, ls in L.items():
        import bisect
        U = []
        for a, b in sorted((a, a + n) for x in ls for t, a, n in x[3] if t == 'w' and n):
            if U and a <= U[-1][1]: U[-1][1] = max(U[-1][1], b)
            else: U.append([a, b])
        S = [u[0] for u in U]
        def touched(a, b): i = bisect.bisect_left(S, b) - 1; return i >= 0 and U[i][1] > a
        W = []; res = collections.defaultdict(set)      # W: (from, to, writer), newest last
        for i, (layer, what, k, ex) in enumerate(ls):
            nm = (layer, J.get(what, what))
            r = [(a, a + n) for t, a, n in ex if t == 'r' and n and touched(a, a + n)]; w = [(a, a + n) for t, a, n in ex if t == 'w' and n]
            for a, b in r:
                need = [(a, b)]
                for x, y, who in reversed(W):
                    nn = []
                    for p, q in need:
                        if y <= p or x >= q: nn.append((p, q)); continue
                        res[nm].add(((a, b), who))
                        if p < x: nn.append((p, x))
                        if y < q: nn.append((y, q))
                    need = nn
                    if not need: break
                if need: res[nm].add(((a, b), 'before the batch'))
            for x in range(len(w)):
                for y in range(x): 
                    if w[x][0] < w[y][1] and w[y][0] < w[x][1]: own['ww', k, what] += 1
                for a, b in r:
                    if w[x][0] < b and a < w[x][1]: own['wr', k, what] += 1
            W += [(a, b, nm) for a, b in w]
        out[key] = res
    return out, own
A, B = load(sys.argv[1]), load(sys.argv[2]); fa, oa = flow(A); fb, ob = flow(B); assert fa.keys() == fb.keys() and len(fa) == 90, len(fa)
bad = n = 0
for key in fa:
    assert fa[key].keys() == fb[key].keys(), key
    for nm in fa[key]:
        n += 1
        if fa[key][nm] != fb[key][nm]:
            bad += 1
            if bad < 6: print('DIFFERENT', key, nm, '\n  attsmall', fa[key][nm] - fb[key][nm], '\n  bundle', fb[key][nm] - fa[key][nm])
print(len(fa), 'lists,', n, 'readers compared,', bad, 'with another writer'); print('own overlaps attsmall', dict(oa)); print('own overlaps bundle  ', dict(ob))
