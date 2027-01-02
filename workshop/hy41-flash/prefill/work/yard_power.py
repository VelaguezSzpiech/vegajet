#!/usr/bin/env python3
"""yard_power.py yard_power.log   shares of made-up engines the verdict refuses, by part (tests/test_hy41_yardstick_shape.cpp). 95 % ranges: Clopper-Pearson."""
import collections, math, re, sys
def tail(n, k, p): return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))
def cp(k, n):
    def solve(f):
        a, b = 0., 1.
        for _ in range(60): m = (a + b) / 2; a, b = (m, b) if f(m) else (a, m)
        return a
    return (0. if k == 0 else solve(lambda p: tail(n, k, p) < .025)), (1. if k == n else solve(lambda p: 1 - tail(n, k + 1, p) > .025))
R = collections.OrderedDict()
for l in open(sys.argv[1]):
    m = re.match(r'RUN (\d+) \| (.*?) \| tokens ([\d.]+) ties ([\d.]+) A1 (\d) A3 (\d) B (\d) C (\d) D (\d) nudges (\d) layer ([\d.]+)', l)
    if m: x = m.groups(); R.setdefault(x[1], {})[int(x[0])] = dict(tokens=float(x[2]) < .005, ties=float(x[3]) < .005, A1=x[4] == '1', A3=x[5] == '1', B=x[6] == '1', C=x[7] == '1', D=x[8] == '1', nudges=x[9] == '1', layer=float(x[10]) > 1)
P = ['tokens', 'ties', 'A1', 'A3', 'B', 'C', 'D', 'nudges', 'layer']; print('%-25s %4s  %s | %-22s %s' % ('refused, %', 'n', ' '.join('%6s' % p for p in P), 'whole verdict', 'without layer check'))
for k, v in R.items():
    n = len(v); f = lambda s: sum(any(e[p] for p in s) for e in v.values()); a, b = f(P), f(P[:-1])
    show = lambda c: '%5.1f (%.0f-%.0f)' % (100 * c / n, *(100 * q for q in cp(c, n))); print('%-25s %4d  %s | %-22s %s' % (k, n, ' '.join('%6.1f' % (100 * f([p]) / n) for p in P), show(a), show(b)))
