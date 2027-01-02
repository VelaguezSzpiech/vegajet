#!/usr/bin/env python3
"""same_decodings.py DIR_A DIR_B   plain and nudge decodings of two engines: everything behind the stamp of 256 bytes must be the same."""
import sys, os
a, b = sys.argv[1:3]; bad = n = 0
for t in sorted(set(os.listdir(a)) & set(os.listdir(b))):
    for f in ['plain'] + ['nudge%d' % k for k in range(1, 9)]:
        x, y = (os.path.join(d, t, f) for d in (a, b))
        if not (os.path.exists(x) and os.path.exists(y)): continue
        same = os.path.getsize(x) == os.path.getsize(y)
        with open(x, 'rb') as p, open(y, 'rb') as q:
            p.seek(256), q.seek(256)
            while same:
                u, v = p.read(1 << 22), q.read(1 << 22); same = u == v
                if not u: break
        n += 1; bad += not same; print(t, f, 'equal' if same else 'DIFFERS')
print('SAME DECODINGS:', n, 'compared,', bad, 'differ'); sys.exit(bool(bad) or not n)
