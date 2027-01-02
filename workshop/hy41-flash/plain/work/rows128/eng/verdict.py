"""verdict.py LOG   rule fixed before the load (way 29 rows128, one run): last logits in both directions and all caches of 1920 positions equal to same8 bit by bit, and rows128 at least 30 us a token faster than same8 on the cards in both
directions (mean of the 15 parts of a pass). One different bit: OUT until the cause is found. 128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); P = {}; D = ('forwards', 'backwards')
for w, d, v in re.findall(r'^PASS PART (\w+) round \d+ (forwards|backwards) cards us/tok per 128 positions: ([\d. ]+)', t, re.M):
    x = [float(a) for a in v.split()]; assert len(x) == 15 and (w, d) not in P, (w, d, len(x)); P[w, d] = sum(x) / 15
if any((w, d) not in P for w in ('same8', 'rows128') for d in D): print('VERDICT: INCOMPLETE'); sys.exit(1)
one = lambda p: len(re.findall(p, t, re.M)) == 1
bits = [one(r'^ARM %s round %d: last logits equal bit by bit, largest difference 0$' % (w, r)) for w in ('rows128', 'same8') for r in (0, 1)] + [one(r'^ARM %s caches of 1920 positions, 42 layers, three cards, [1-9][\d.]* MB: equal bit by bit$' % w) for w in ('rows128',)]
alive = 'all logits are zero' not in t; names = bool(re.search(r'^ROWS128 128 rows from \d+: plans mixed 18, kept 23, latents 42 and 61 other products', t, re.M)) and bool(re.search(r'^PIECES 166 small and 125 large products', t, re.M))
for (w, d), v in sorted(P.items()): print(f'{w:9s}{d:10s}{v:8.1f} us a token {1e6 / v:6.1f} tok/s MEASURED' + ('' if w == 'same8' else f'   saved {P["same8", d] - v:6.1f}'))
s = [P['same8', d] - P['rows128', d] for d in D]; same = all(bits) and alive and not re.search('FAIL|FATAL|DIFFER', t); ok = same and names and min(s) >= 30
print(f'VERDICT: bits {"equal" if same else "NOT PROVEN EQUAL " + str(bits)}, 128 rows in all layers {"yes" if names else "NOT SHOWN"}, saved {s[0]:.1f} / {s[1]:.1f}, line 30: ' + ('KEEP' if ok else 'OUT')); sys.exit(not ok)
