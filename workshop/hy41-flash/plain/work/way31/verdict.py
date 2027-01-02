"""verdict.py LOG   rule fixed before the load (way 31 rows128all, one run, three arms): last logits in both directions and all caches of 1920 positions equal to exact64 bit by bit for rows128 and rows128all, and rows128all at least 30 us a
token faster than rows128 on the cards in both directions (mean of the 15 parts of a pass). One different bit: OUT until the cause is found."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); P = {}; D = ('forwards', 'backwards'); A = ('exact64', 'rows128', 'rows128all')
for w, d, v in re.findall(r'^PASS PART (\w+) round \d+ (forwards|backwards) cards us/tok per 128 positions: ([\d. ]+)', t, re.M):
    x = [float(a) for a in v.split()]; assert len(x) == 15 and (w, d) not in P, (w, d, len(x)); P[w, d] = sum(x) / 15
if any((w, d) not in P for w in A for d in D): print('VERDICT: INCOMPLETE'); sys.exit(1)
one = lambda p: len(re.findall(p, t, re.M)) == 1
bits = [one(r'^ARM %s round %d: last logits equal bit by bit, largest difference 0$' % (w, r)) for w in A for r in (0, 1)] + [one(r'^ARM %s caches of 1920 positions, 42 layers, three cards, [1-9][\d.]* MB: equal bit by bit$' % w) for w in A[1:]]
names = [bool(re.search(p, t, re.M)) for p in (r'^ROWS128 128 rows from \d+: plans mixed 18, kept 23, latents 42 and ', r'^ATTEND position \d+: ', r'^SMALL 1: ', r'^LATENTS position (?!0:)\d+: 30 window and (?:11|12) sparse layers in the new kernel, 0 in today', r'^COUNTS \d+ launches')]
for (w, d), v in sorted(P.items()): print(f'{w:11s}{d:10s}{v:8.1f} us a token {1e6 / v:6.1f} tok/s MEASURED' + (f'   saved {P["rows128", d] - v:6.1f}' if w == A[2] else ''))
s = [P['rows128', d] - P['rows128all', d] for d in D]; same = all(bits) and 'all logits are zero' not in t and not re.search('FAIL|FATAL|DIFFER', t); ok = same and all(names) and min(s) >= 30
print(f'VERDICT: bits {"equal" if same else "NOT PROVEN EQUAL " + str(bits)}, new forms {"shown" if all(names) else "NOT SHOWN " + str(names)}, saved {s[0]:.1f} / {s[1]:.1f}, line 30: ' + ('KEEP' if ok else 'OUT')); sys.exit(not ok)
