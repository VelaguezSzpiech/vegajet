#!/usr/bin/env python3
"""experts.py LOG   GB/s of the expert launches of a traced run (one row: 16 experts a layer), slowest card per layer, by format; floors for k rows from the distinct experts of the CPU reference."""
import collections, contextlib, io, sys, os
R='/srv/dev/projects/hy41-flash/'
log=os.path.abspath(sys.argv[1]); ROWS=sys.argv[2] if len(sys.argv)>2 else '1'; ENTRY=sys.argv[3] if len(sys.argv)>3 else ''; sys.argv=['x']; sys.path.insert(0,R+'ffn/work/verify')
with contextlib.redirect_stdout(io.StringIO()): import launches as L
F={16:'IQ2_XXS',22:'IQ2_S',18:'IQ3_XXS',21:'IQ3_S',23:'IQ4_XS'}
lay={int(a[0]):(int(a[1]),int(a[2]),int(a[3]),int(a[4]),int(a[5])) for a in map(str.split,open('/srv/dev-bulk/builds/hy41/draft2/vr/exb.txt'))}
t=collections.defaultdict(dict)
for s in open(log,errors='replace'):
    if s.startswith('MRI '):
        d=dict(x.split('=',1) for x in s.split()[1:] if '=' in x)
        if 'part' in d and 'layer' in d and 'at' not in d and d.get('rows','1')==ROWS and (d.get('entry') or ENTRY)==ENTRY: t[d['part'],int(d['layer'])][d['card']]=float(d['us'])
for part,fi,bi in (('expert_gate/up',0,3),('expert_down',2,4)):
    g=collections.defaultdict(list)
    for l,v in lay.items():
        c=t.get((part,l))
        if c: g[F[v[fi]]+('+'+F[v[1]] if fi==0 and v[1]!=v[0] else '')].append((max(c.values()),min(c.values()),16*v[bi]))
    T=B=0
    for f,x in sorted(g.items()):
        us,by=sum(a[0] for a in x),sum(a[2] for a in x); T+=us; B+=by
        print(f'{part:15} {f:16} {len(x):2} layers {us/len(x):6.2f} us a layer (fastest card {sum(a[1] for a in x)/len(x):6.2f}) {by/len(x)/1e6:6.2f} MB  {by/us/1e3:5.0f} GB/s')
    if T: print(f'{part:15} all              {T:6.0f} us {B/1e6:7.1f} MB {B/T/1e3:5.0f} GB/s; floor at 862 GB/s {B/862e3:.0f} us')
    for case in ('short','long'):
        print(f'  {case}: distinct experts a layer, MB, floor us at k = 1..4:', ' | '.join(f'{16*u:.1f} {B*u/1e6:.0f} {B*u/862e3:.0f}' for u in [1]+[L.U[L.UN[case]][str(k)]/16 for k in (2,3,4)]))
