#!/usr/bin/env python3
"""yard_final.py yard_power2.log   FINAL RULE: refused if tokens or ties have a share under 0.5 %, or B, C, D, the nudges or the layer check fail. A1 is a remark, A3 decides nothing (B carries it); its cross-check must never fail while B holds.
For comparison the old rule. Share of made-up engines the verdict refuses: old rule (A1, A3) and new rule (A3': a best token may differ after forcing if its lead is at most 2 L).
Two readings of "lead in the plain decoding": P = decoding without forcing, F = decoding with the choices of the prefill (the one it is compared with). 95 % ranges: Clopper-Pearson."""
import collections, math, re, sys
def tail(n, k, p): return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))
def cp(k, n):
    def solve(f):
        a, b = 0., 1.
        for _ in range(50): m = (a + b) / 2; a, b = (m, b) if f(m) else (a, m)
        return a
    return (0. if k == 0 else solve(lambda p: tail(n, k, p) < .025)), (1. if k == n else solve(lambda p: 1 - tail(n, k + 1, p) > .025))
R = collections.OrderedDict()
for l in open(sys.argv[1]):
    m = re.match(r'RUN (\d+) \| (.*?) \| tokens ([\d.]+) ties ([\d.]+) A1 (\d) A3 (\d) B (\d) C (\d) D (\d) nudges (\d) layer ([\d.]+)', l)
    if m: x = m.groups(); R.setdefault(x[1], {})[int(x[0])] = dict(tokens=float(x[2]) < .005, ties=float(x[3]) < .005, A1=x[4] == '1', A3=x[5] == '1', B=x[6] == '1', C=x[7] == '1', D=x[8] == '1', nudges=x[9] == '1', layer=float(x[10]) > 1, P=False, F=False, over=False, okP=0, okF=0, other=0, texts=0, last=0)
    m = re.match(r'LEAD (\d+) \| (.*?) \| text (\d) L (\S+) left (\S+) settled (\d) last (\d) \|(.*)', l)
    if m:
        e = R[m[2]][int(m[1])]; L = float(m[4]); e['texts'] += 1; e['last'] += m[7] == '0'
        if m[6] == '0': e['P'] = e['F'] = True
        for q in m[8].split(';'):
            q = q.split()
            if not q: continue
            e['other'] += 1
            for v, x in (('P', q[1]), ('F', q[2])):
                if float(x) <= 2 * L: e['ok' + v] += 1
                else:
                    e[v] = True
                    if v == 'F': e['over'] = True
REST = ['tokens', 'ties', 'B', 'C', 'D', 'nudges']
print('refused in %                   n |' + ''.join('%7s' % p for p in REST + ['layer', 'A1', 'A3', "A3'P", "A3'F"]) + ' | old whole      | FINAL whole     | FINAL without layer check | cross-check fails while B holds')
for k, v in R.items():
    v = {i: e for i, e in v.items() if e['texts'] == 4}; n = len(v)
    if not n: continue
    f = lambda s: sum(any(e[p] for p in s) for e in v.values()); show = lambda s: (lambda c: '%5.1f (%.0f-%.0f)' % (100 * c / n, *(100 * q for q in cp(c, n))))(f(s))
    print('%-28s %4d |' % (k, n) + ''.join('%7.1f' % (100 * f([p]) / n) for p in REST + ['layer', 'A1', 'A3', 'P', 'F']) + ' | %-14s | %-15s | %-25s | %d' % (show(REST + ['layer', 'A1', 'A3']), show(REST + ['layer']), show(REST), sum(e['over'] and not e['B'] for e in v.values())))
print('\ntokens that differ after forcing, per engine of four texts: all, tolerated P, tolerated F; engines with at least one tolerated token P / F; engines with a changed last token')
for k, v in R.items():
    v = [e for e in v.values() if e['texts'] == 4]; n = len(v)
    if n: print('%-28s %6.2f %6.2f %6.2f   %5.1f %% / %5.1f %%   %5.1f %%' % (k, *(sum(e[x] for e in v) / n for x in ('other', 'okP', 'okF')), *(100 * sum(e[x] > 0 for e in v) / n for x in ('okP', 'okF', 'last'))))
