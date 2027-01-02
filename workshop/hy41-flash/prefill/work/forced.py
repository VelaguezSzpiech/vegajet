#!/usr/bin/env python3
"""forced.py   every forced choice of the exact runs, one line per text, position and layer, with the distance at 32, 64 and 128 rows.
'-': the text was judged at that size and this choice was the same as in decoding. blank: never judged at that size. Newest log per text and size counts."""
import glob, os, re
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cards'); run, tie = {}, {}
for f in sorted(glob.glob(D + '/v1*-b*.log'), key=os.path.getmtime):
    seen = {}
    for l in open(f, errors='replace'):
        m = re.match(r'JUDGE +(\w+)(?:-whole)? way whole rows (\d+)(.*)', l)
        if not m: continue
        k = (m[1], int(m[2])); q = re.search(r'forced: pos (\d+) layer (\d+), left out (\d+), taken (\d+); distance (\S+), limit (\S+)', m[3]); seen.setdefault(k, {})
        if q: seen[k][int(q[1]), int(q[2])] = (q[3], q[4], float(q[5]), float(q[6]))
        if re.match(r': (PASS|FAIL)', m[3]): run[k] = os.path.basename(f)
    for k in seen:
        if run.get(k) == os.path.basename(f): tie[k] = seen[k]
print('FORCED text pos layer experts(left out>taken) | distance/limit at 32 | at 64 | at 128 rows')
for t in sorted({k[0] for k in run}):
    for pl in sorted({x for k in run if k[0] == t for x in tie[k]}):
        cell = ['' if (t, n) not in run else '%.1e/%.1e %s>%s' % (tie[t, n][pl][2], tie[t, n][pl][3], *tie[t, n][pl][:2]) if pl in tie[t, n] else '-' for n in (32, 64, 128)]
        new = ' NEW at 128' if cell[2] not in ('', '-') and cell[1] == '-' and cell[0] in ('', '-') else ''
        print('FORCED %-5s pos %3d layer %2d | %s%s%s' % (t, pl[0], pl[1], ' | '.join(cell), new, ' (first 15 positions, shared by code and de)' if t in ('code', 'de') and pl[0] < 15 else ''))
print('FORCED runs: ' + ', '.join('%s %d rows %s' % (k[0], k[1], run[k]) for k in sorted(run)))
