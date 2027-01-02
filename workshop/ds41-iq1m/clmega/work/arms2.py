#!/usr/bin/env python3
"""arms.py          prints the arm list for VJ_IQ_SWEEP_OPTS (16 runs of a 2^(8-4) plan of resolution IV + extra arms)
arms.py LOG        main effect of every factor from the RAW ARM lines, blocked by round; bootstrap interval over rounds
Main effects are free of each other and of all pair interactions; pairs are confounded with pairs."""
import itertools, random, re, statistics as st, sys
F = ['codevram', 'kavram', 'nofence', 'engram+tap', 'rawsel+csanew+unioncache', 'gu1s+gu1q+hybrid', 'head1+headpar', 'parcopy']
X = ['+m6z', '+router1', '+router1+routerrow']          # on top of all factors
D = ['unioncache', 'nofence', 'parcopy', 'hybrid']      # all factors without this one
rows = []
for a, b, c, d in itertools.product((1, 0), repeat=4):
    x = lambda *v: 1 if sum(1 - i for i in v) % 2 == 0 else 0
    rows.append((a, b, c, d, x(a, b, c), x(a, b, d), x(a, c, d), x(b, c, d)))
names = ['+'.join(f for f, on in zip(F, r) if on) or 'none' for r in rows]
if len(sys.argv) < 2:
    assert len(set(rows)) == 16 and rows[0] == (1,)*8 and rows[-1] == (0,)*8
    for i in range(8): assert sum(r[i] for r in rows) == 8
    for i, j in itertools.combinations(range(8), 2): assert sum(r[i] and r[j] for r in rows) == 4
    print(','.join(names + [names[0] + x for x in X] + ['+'.join(w for w in names[0].split('+') if w != d) for d in D])); sys.exit()
raw, info = {}, {}
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'RAW ARM m=(\d+) pos=(\d+) arm=(\d+) opt=\S+((?: [\d.]+)+)', l)
    if m: raw.setdefault((int(m[2]), int(m[1])), {})[int(m[3])] = [float(v) for v in m[4].split()]
    m = re.match(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?p25=(\S+) median=(\S+) p75=(\S+) ms .*?equal (\S+) relL2=(\S+) tokens_differ=(\d+)', l)
    if m: info[int(m[2]), int(m[1]), int(m[3])] = m.groups()[3:]
random.seed(1)
def ci(v):
    b = sorted(st.median(random.choices(v, k=len(v))) for _ in range(2000)); return b[50], b[1949]
for (pos, m), arm in sorted(raw.items()):
    print(f'\n== position {pos}, {m} row(s)')
    for a in sorted(arm):
        i = info.get((pos, m, a))
        n = names[a] if a < 16 else 'ALL' + (X + ['-' + d for d in D])[a - 16]
        print(f'  arm {a:2d} median {i[1]} ({i[0]}-{i[2]}) ms  equal {i[3]} relL2 {i[4]} tokens_differ {i[5]}  {n}')
    if all(a in arm for a in range(16)):
        n = min(len(arm[a]) for a in range(16))
        for i, f in enumerate(F):
            e = [1000*(st.mean(arm[a][k] for a in range(16) if rows[a][i]) - st.mean(arm[a][k] for a in range(16) if not rows[a][i])) for k in range(n)]
            lo, hi = ci(e); print(f'  effect {f:18s} {st.median(e):+8.0f} us  (95 % {lo:+.0f} .. {hi:+.0f}, {n} rounds)')
        for a, b, t in ((0, 15, 'all on - all off'), (16, 0, X[0]), (17, 0, X[1]), (18, 0, X[2]), *((19 + i, 0, '-' + d) for i, d in enumerate(D))):
            if a in arm:
                e = [1000*(p - q) for p, q in zip(arm[a], arm[b])]; lo, hi = ci(e); print(f'  pair   {t:18s} {st.median(e):+8.0f} us  (95 % {lo:+.0f} .. {hi:+.0f})')
