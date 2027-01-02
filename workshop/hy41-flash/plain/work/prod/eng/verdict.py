"""verdict.py LOG   rule fixed before the load: every bit of sites2 (and exact64), and same8 at least 30 us a token faster than sites2 on the cards in both directions over 1920 positions (mean of the 15 parts of a pass)"""
import re, sys
t = open(sys.argv[1]).read(); P = {}
for w, d, v in re.findall(r'^PASS PART (\w+) round \d+ (forwards|backwards) cards us/tok per 128 positions: ([\d. ]+)', t, re.M):
    x = [float(a) for a in v.split()]; assert len(x) == 15 and (w, d) not in P, (w, d, len(x)); P[w, d] = sum(x) / 15
need = [(w, d) for w in ('sites2', 'same8') for d in ('forwards', 'backwards')]
if any(k not in P for k in need): print('VERDICT: INCOMPLETE'); sys.exit(1)
bits = [len(re.findall(r'^ARM same8 round %d: last logits equal bit by bit, largest difference 0$' % r, t, re.M)) == 1 for r in (0, 1)] + [bool(re.search(r'^ARM same8 caches of 1920 positions, 42 layers, three cards, [\d.]+ MB: equal bit by bit$', t, re.M))]
own = [len(re.findall(r'^ARM sites2 round %d: last logits equal bit by bit' % r, t, re.M)) == 1 for r in (0, 1)]; names = len(re.findall(r'^EXPERTS 41 layers checked, wide 1$', t, re.M)) >= 1 and bool(re.search(r'^SITES (8[34]) of \1 with 8 mixes', t, re.M)) and bool(re.search(r'^PIECES 166 small and 125 large products', t, re.M))
for (w, d), v in sorted(P.items()): print(f'{w:9s}{d:10s}{v:8.1f} us a token {1e6 / v:6.1f} tok/s' + ('' if w == 'sites2' else f'   saved {P["sites2", d] - v:6.1f}'))
s = [P['sites2', d] - P['same8', d] for d in ('forwards', 'backwards')]; same = all(bits + own) and 'FAIL' not in t and 'FATAL' not in t
print(f'VERDICT: bits {"equal" if same else "NOT PROVEN EQUAL " + str(bits + own)}, new forms in all layers {"yes" if names else "NOT SHOWN"}, saved {s[0]:.1f} / {s[1]:.1f}, line 30: ' + ('KEEP' if same and names and min(s) >= 30 else 'OUT'))
