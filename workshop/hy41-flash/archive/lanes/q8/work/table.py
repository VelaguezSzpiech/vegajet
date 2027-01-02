#!/usr/bin/env python3
# table.py LOG...  per shape: kexp's loop (arm b1) against the best arm of lane q8, median of 5 (us), spread, share of the read floor, gain per token
import re, sys
P = re.compile(r'^MEASURED args=(\S+) (\S+)\s+(\S+)\s+(\d+) groups chain\s+([\d.]+) us \(([\d.]+)\.\.([\d.]+)\)\s+\d+ % of floor\s+([\d.]+), .*?free\s+([\d.]+) us; relL2 (\S+)(.*)$')
T, times = {}, {}
for f in sys.argv[1:]:
    for l in open(f, errors='replace'):
        if m := P.match(l): T.setdefault((m[1], m[2]), []).append((float(m[5]), m[3], int(m[4]), float(m[6]), float(m[7]), float(m[8]), float(m[9]), m[10], 'WRONG' in m[11]))
        elif m := re.match(r'^BEST args=(\S+) (\S+) .*x\s*(\d+) =', l): times[m[1], m[2]] = int(m[3])
print('| args | shape | floor | kexp b1 | best q8 | arm | spread | share | free | gain us/token |\n|---|---|--:|--:|--:|---|---|--:|--:|--:|')
for (a, s), r in T.items():
    if any(x[8] for x in r): print('WRONG RESULT in', a, s, [x[1] for x in r if x[8]])
    r = [x for x in r if not x[8]]
    old = min((x for x in r if x[1].startswith('b1')), default=None); new = min((x for x in r if not x[1].startswith('b1')), default=None)
    if not new: continue
    g = (old[0] - new[0]) * times.get((a, s), 0) if old else None
    print(f"| {a} | {s} | {new[5]:.2f} | {old[0] if old else '-'} | {new[0]:.2f} | {new[1]} ({new[2]}) | {new[3]:.2f}..{new[4]:.2f} | {100*new[5]/new[0]:.0f} % | {new[6]:.2f} | {'-' if g is None else round(g)} |")
