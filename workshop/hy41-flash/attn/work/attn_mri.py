#!/usr/bin/env python3
import collections, pathlib, re, sys
s=pathlib.Path(sys.argv[1]).read_text()
groups=collections.defaultdict(lambda: collections.defaultdict(float))
start=None
for line in s.splitlines():
    m=re.match('== RANGE from=(\\d+)',line)
    if m: start=int(m[1])
    m=re.match(r'LEVEL arm=(\S+) layer=(\d+) part=(\S+) card=(\d) us=([\d.]+)',line)
    if not m: continue
    arm,l,part,c,us=m.groups()
    if part not in ('attend','query_norm','index_store','query_norm+q_b+k_b+attend+values'): continue
    groups[start,arm,part,int(c)][int(l)]+=float(us)
for (pos,arm,part,c),layers in sorted(groups.items()):
    if c!=0: continue
    sparse={0,*range(1,42,4)}
    expected=sparse if part=='index_store' else set(range(42))
    ranks=[groups[pos,arm,part,k] for k in range(3)]
    if any(set(g)!=expected for g in ranks): raise SystemExit(f'incomplete: {pos} {arm} {part}')
    w=sum(v for l,v in layers.items() if l not in sparse)/30
    sp=sum(v for l,v in layers.items() if l in sparse)/12
    print(f'{pos} {arm} {part} rank0={sum(layers.values()):.2f} window={w:.2f} sparse={sp:.2f} max_rank={max(sum(g.values()) for g in ranks):.2f}')
if not groups: raise SystemExit('missing stamps')
