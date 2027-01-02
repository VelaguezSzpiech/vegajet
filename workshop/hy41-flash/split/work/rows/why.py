#!/usr/bin/env python3
# why.py TRACE...   replays a stored launch with one limit taken away at a time, and shows when the groups end (wave 0 of each)
import os, sys, collections
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import card
V = [('as is', {}), ('no arithmetic', dict(valu_cost=.01)), ('no latency', dict(lat_l1=4, lat_l2=4, lat_dram=4, lat_lds=4, lat_sm=4, lat_sm_miss=4)), ('scalar loads free', dict(lat_sm=4, lat_sm_miss=4)),
     ('memory without limit', dict(dram=1e7, l2=1e7)), ('address unit free', dict(ta=.1, l1=1e6)), ('launch and group start free', dict(launch=0, group=0, group_wave=0))]
for f in sys.argv[1:]:
    s = card.Stored(f); r = s.play([v for _, v in V], 4)
    print(f.split('/')[-1]); b = r[0]
    print('  base', {k: round(v, 2) for k, v in b.items()})
    for (n, _), x in zip(V, r): print(f'  {n:28} {x["us"]:7.2f}  {x["us"]-b["us"]:+.2f}')
    os.environ['SIM_TL'] = f + '.tl'; s.play([{}]); del os.environ['SIM_TL']
    import glob
    t = glob.glob(f + '.tl.*')[0]; last = {}; first = {}; act = collections.Counter()
    for l in open(t):
        g, pc, a, e = l.split(); g = int(g); a, e = float(a), float(e); first.setdefault(g, a); last[g] = max(last.get(g, 0), e); act[int(a // 1725)] += 1
    os.remove(t); end = sorted(last.values()); n = len(end); T = end[-1]
    print('  groups end (us) at 1, 10, 25, 50, 75, 90, 99, 100 %:', [round(end[min(n - 1, int(q * n))] / 1725, 1) for q in (.01, .1, .25, .5, .75, .9, .99, 1)])
    print('  mean group running', round(sum(last[g] - first[g] for g in last) / n / T, 2), ' instructions of wave 0 per us:', [act[i] for i in range(int(T // 1725) + 1)])
