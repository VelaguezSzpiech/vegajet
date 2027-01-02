"""verdict32.py LOG   rule of the coordinator, fixed before the load: rows256 (32) at least 30 us a token less than rows128all (31) in both directions on 1920 positions (cards, whole pass), last logits and caches of every way bit-equal, all passes done,
and the engine's own count shows that every kernel of the way ran in batches of 256 rows on the cards."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); A = ('exact64', 'rows128all', 'rows256'); D = ('forwards', 'backwards'); P = {}
for w, d, n, v in re.findall(r'^PASS SPEED (\w+) round \d+ (forwards|backwards) batch=\d+ tokens=(\d+): cards ([\d.]+) us/tok', t, re.M):
    if n != '1920' or (w, d) in P: print('VERDICT: not a run of one pass of 1920 tokens a direction'); sys.exit(1)
    P[w, d] = float(v)
if set(P) != {(w, d) for w in A for d in D}: print('VERDICT: INCOMPLETE, not a run of ' + ', '.join(A)); sys.exit(1)
one = lambda p: len(re.findall(p, t, re.M)) == 1
bits = [one(r'^ARM %s round %d: last logits equal bit by bit, largest difference 0$' % (w, r)) for w in A for r in (0, 1)] + [one(r'^ARM %s caches of 1920 positions, 42 layers, three cards, [1-9][\d.]* MB: equal bit by bit$' % w) for w in A[1:]] + [one(r'^TURNS %s: 2 of 2 passes$' % w) for w in A]
ran = one(r'^ROWS256 RAN rows256: 14 batches of 256 rows, 10 kernels of its own, 0 never in one: PASS$') and one(r'^ROWS128 RAN rows128all: 30 batches of 128 rows, 10 kernels of its own, 0 never in one: PASS$')
for (w, d), v in sorted(P.items()): print(f'{w:11s}{d:10s}{v:8.1f} us a token {1e6 / v:6.1f} tok/s MEASURED' + (f'   saved {P["rows128all", d] - v:6.1f}' if w == 'rows256' else ''))
s = [P['rows128all', d] - P['rows256', d] for d in D]; same = all(bits) and 'all logits are zero' not in t and not re.search('FAIL|FATAL|DIFFER', t); ok = same and ran and min(s) >= 30
print(f'VERDICT: bits {"equal" if same else "NOT PROVEN EQUAL"}, batches of 256 rows {"counted" if ran else "NOT SHOWN"}, saved {s[0]:.1f} / {s[1]:.1f}, line 30: ' + ('KEEP' if ok else 'OUT')); sys.exit(not ok)
