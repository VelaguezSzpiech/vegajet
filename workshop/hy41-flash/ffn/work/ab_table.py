#!/usr/bin/env python3
"""ab_table.py LOG   Table of codepack-run.sh ab: whole steps per form, exactness, and the slowest-card sum of every part per form."""
import collections, re, sys
part = collections.defaultdict(lambda: collections.defaultdict(dict))
for l in open(sys.argv[1], errors='replace'):
    if re.match(r'(MEASURED case|EXACT|MEASURED step|MEASURED whole)', l): print(l.rstrip())
    m = re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+)', l)
    if m:
        n, _, f = m[2].partition('@'); part[n][f or 'today'].setdefault(int(m[1]), []).append(float(m[4]))
forms = [f for f in ('today', 'pack', 'site', 'tail') if any(f in p for p in part.values())] or ['today']; last = forms[-1]
s = {n: {f: sum(max(v) for v in p.get(f, {}).values()) for f in forms} for n, p in part.items()}
print(f'{"part":28}' + ''.join(f'{f:>10}' for f in forms) + f'{last+"-today":>12}')
for n, v in sorted(s.items(), key=lambda x: x[1][last] - x[1]['today']): print(f'{n:28}' + ''.join(f'{v[f]:10.1f}' for f in forms) + f'{v[last]-v["today"]:12.1f}')
if s: print(f'{"sum":28}' + ''.join(f'{sum(v[f] for v in s.values()):10.1f}' for f in forms))
