#!/usr/bin/env python3
"""yard_thin.py yard_power.log [KEEP]   the count of changed best tokens again, each change kept with chance KEEP (cards 2.4 a nudge, model 10.2): refused = share of all 6561 exchanges under 0.5 %.
ROUGH: changes are dropped one by one and independently; on the cards they come in groups (three early ties flipped six tokens together)."""
import collections, random, re, sys
KEEP = float(sys.argv[2]) if len(sys.argv) > 2 else 2.4 / 10.2; R = random.Random(20261226); DRAWS = 40
def share(x):
    sums = {0: 1.0}
    for t in x:
        n = collections.defaultdict(float)
        for v, w in sums.items():
            for c in t: n[v + c] += w / len(t)
        sums = n
    seen = sum(t[0] for t in x); return sum(w for v, w in sums.items() if v >= seen)
thin = lambda c: sum(R.random() < KEEP for _ in range(c)); out = collections.OrderedDict()
for l in open(sys.argv[1]):
    m = re.match(r'COUNT (\d+) \| (.*?) \| tokens (.*?) ; ties ', l)
    if not m: continue
    x = [[int(c) for c in t.split()] for t in m[3].split(';')]; assert len(x) == 4 and all(len(t) == 9 for t in x), l
    a = out.setdefault(m[2], [0, 0, 0.0, 0.0]); a[0] += 1; a[1] += share(x) < .005; a[2] += sum(share([[thin(c) for c in t] for t in x]) < .005 for _ in range(DRAWS)) / DRAWS; a[3] += sum(sum(t[1:]) for t in x) / 32
print('kind | engines | refused as in the model % | refused scaled % | tokens a nudge in the model')
for k, a in out.items(): print('%-26s %4d %6.1f %6.1f %6.2f' % (k, a[0], 100 * a[1] / a[0], 100 * a[2] / a[0], a[3] / a[0]))
