#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_tl_long.py TL GROUP [FROM TO]   Steps of 60 cycles or more, card loads and stores of one group; with FROM TO every instruction between these numbers."""
import re, sys
g = [(int(a.split()[1], 16), int(a.split()[2]), int(a.split()[3]), re.sub(' +', ' ', t)) for a, t in (l.rstrip('\n').split('\t') for l in open(sys.argv[1])) if a.split()[0] == sys.argv[2]]
if len(sys.argv) > 4:
    for i in range(int(sys.argv[3]), min(int(sys.argv[4]), len(g))): print(f'{i} {g[i][1]/1725:.3f} {g[i][2]-g[i][1]} {g[i][3][:60]}')
elif sys.argv[2] == 'all' or len(sys.argv) == 3 and sys.argv[2] == 'sum': pass
else:
    print(len(g), 'instructions, end', round(g[-1][2]/1725, 2))
    for i, x in enumerate(g):
        if x[2]-x[1] > 60 or 'glc' in x[3]: print(f'{i:5} {x[1]/1725:6.2f} {(x[2]-x[1])/1725:5.2f}  {x[3][:60]}')
