#!/usr/bin/env python3
# cmp.py LOG  every shape and arm with card arguments: median of each pass, worst sample, relL2
import re, sys
P = re.compile(r'^MEASURED args=card (\S+)\s+(\S+)\s+(\d+) groups chain\s+([\d.]+) us \(([\d.]+)\.\.([\d.]+)\)\s+\d+ % of floor\s+([\d.]+), .*?relL2 (\S+)(.*)$')
T = {}
for l in open(sys.argv[1], errors='replace'):
    if m := P.match(l): T.setdefault(m[1], {}).setdefault((m[2], int(m[3])), []).append((float(m[4]), float(m[6]), float(m[7]), m[8] + m[9]))
for s, a in T.items():
    print(f"{s:9s} floor {next(iter(a.values()))[0][2]:6.2f} | " + ' | '.join(f"{k[0]}({k[1]}) {'/'.join('%.2f' % x[0] for x in v)} max {max(x[1] for x in v):.1f} e{max(x[3] for x in v)}" for k, v in sorted(a.items(), key=lambda q: max(x[0] for x in q[1]))[:5]) + ' || kexp ' + ' '.join(f"{k[1]}:{'/'.join('%.2f' % x[0] for x in v)}" for k, v in a.items() if k[0][0] == 'b'))
