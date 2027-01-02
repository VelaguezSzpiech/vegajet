"""verdict.py LOG   rule fixed before the load: every bit of exact64, and same8small at least 30 us a token faster than same8 on the cards in both directions over 1920 positions (mean of the 15 parts of a pass)"""
import re, sys
t = open(sys.argv[1]).read(); P = {}; A = ('exact64', 'same8', 'same8small')
for w, d, v in re.findall(r'^PASS PART (\w+) round \d+ (forwards|backwards) cards us/tok per 128 positions: ([\d. ]+)', t, re.M):
    x = [float(a) for a in v.split()]; assert len(x) == 15 and (w, d) not in P, (w, d, len(x)); P[w, d] = sum(x) / 15
if any((w, d) not in P for w in A for d in ('forwards', 'backwards')): print('VERDICT: INCOMPLETE'); sys.exit(1)
bits = [len(re.findall(rf'^ARM {w} round {r}: last logits equal bit by bit, largest difference 0$', t, re.M)) == 1 for w in A for r in (0, 1)] + [bool(re.search(rf'^ARM {w} caches of 1920 positions, 42 layers, three cards, [\d.]+ MB: equal bit by bit$', t, re.M)) for w in A]
sites = len(re.findall(r'^SITES 84 of 84 with 8 mixes with joined reads$', t, re.M)) >= 2; pieces = len(re.findall(r'^PIECES 166 small and 125 large products in vj_hy41_pre_diag, piece lengths of today$', t, re.M)) >= 2; names = sites and pieces and len(re.findall(r'^SMALL 1: query norm 42, index store 12, top 16 4[01], plan 4[01] launches checked, 13[46] in all$', t, re.M)) >= 1
for (w, d), v in sorted(P.items()): print(f'{w:12s}{d:10s}{v:8.1f} us a token {1e6 / v:6.1f} tok/s')
s = [P['same8', d] - P['same8small', d] for d in ('forwards', 'backwards')]; same = all(bits) and 'FAIL' not in t and 'FATAL' not in t
print(f'VERDICT: bits {"equal" if same else "NOT PROVEN EQUAL " + str(bits)}, joined sites, pieces and small launches in all layers {"yes" if names else "NOT SHOWN"}, saved against same8 {s[0]:.1f} / {s[1]:.1f}, line 30: ' + ('KEEP' if same and names and min(s) >= 30 else 'OUT'))
