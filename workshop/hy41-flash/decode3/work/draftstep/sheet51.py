#!/usr/bin/env python3
"""sheet51.py [LOG ENTRY CASE]   Draft step of today launch by launch, MEASURED with stamps (arm with @dmri): net us = step from stamp to stamp less 1.6 us for the stamp itself and its gap."""
import re, sys, collections
log, e, case = (sys.argv[1:]+['/srv/dev/projects/hy41-flash/draft2/work/cards/climb51.log', '13', 'code'][len(sys.argv)-1:])[:3]
d = collections.defaultdict(dict); host = ''
for l in open(log, errors='replace'):
    m = re.match(r'MRI DRAFT launch=(\d+) kernel=(\S+) card=(\d) us=([\d.]+) entry=(\d+) case=(\S+)', l)
    if m and m[5] == e and m[6] == case: d[int(m[1])][int(m[3])] = (m[2].replace('vj_hy41_draft_', ''), float(m[4]))
    elif l.startswith(f'MRI DRAFT entry={e} case={case} '): host = l[:140].strip()
if not d: sys.exit('no such entry')
k = collections.defaultdict(lambda: [0, 0., 0., 0.]); print(host)
for i in d:
    n = d[i][0][0]; k[n][0] += 1
    for c in d[i]: k[n][1+c] += d[i][c][1]-1.6
print('launch, times a step, net us a step on cards 0 1 2, slowest a launch')
for n in sorted(k, key=lambda n: -max(k[n][1:])): v = k[n]; print(f'{n:26s}{v[0]:3d} {v[1]:8.1f}{v[2]:8.1f}{v[3]:8.1f} {max(v[1:])/v[0]:7.1f}')
s = [sum(v[j] for v in k.values()) for j in range(4)]; print(f'SUM {s[0]} launches {s[1]:.0f} {s[2]:.0f} {s[3]:.0f}')
