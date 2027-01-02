#!/usr/bin/env python3
"""Every launch of one draft (depth 5, word choice with prune), mean over the drafts of the prune-timeline arms, host microseconds after 'commit over'."""
import sys, collections as C
from statistics import mean, median
sys.path.insert(0,'.')
import draft_tl, re
log,tl='cards/drafttrace1.log','cards/drafttrace1.draft_tl.tsv'
arm={};order=[]
for l in open(log,errors='replace'):
    m=re.search(r'SPEC DRAFT pos=(\d+) timeline=(-?\d+)',l)
    if m: order.append(int(m[2]))
    m=re.search(r'MEASURED SPEC (dspark-depth-5-early\S*) (\S+) prompt',l)
    if m:
        for t in order:
            if t>=0: arm[t]=m[1]
        order=[]
raw=C.defaultdict(list)
for l in open(tl):
    f=l.rstrip('\n').split('\t')
    if f[0]=='P': raw[int(f[1]),int(f[2])].append(f)
M,K,_=draft_tl.load(tl)
S=[s for s in M if arm.get(s,'').endswith('prune-timeline') and all((s,r) in raw for r in range(3))]
print('drafts',len(S),'packets per draft and card',{tuple(len(raw[s,r]) for r in range(3)) for s in S})
def host(s,r,g):
    g0,h0,g1,h1=K[s][r]; return h0+(g-g0)*(h1-h0)/(g1-g0)
T=C.defaultdict(list)
for s in S:
    t0=M[s]['commit over']
    for r in range(3):
        for i,f in enumerate(raw[s,r]): T[r,i].append(((host(s,r,int(f[10]))-t0)/1e3,(host(s,r,int(f[11]))-t0)/1e3,f[4],f[5],f[7]))
if __name__=='__main__':
    print('commit over -> cards over',mean((M[s]['cards over']-M[s]['commit over'])/1e3 for s in S),' begin -> commit over',mean((M[s]['commit over']-M[s]['begin'])/1e3 for s in S))
    n=max(i for r,i in T)+1
    for i in range(n):
        o=[]
        for r in range(3):
            v=T.get((r,i))
            if not v: o.append(' '*40); continue
            b=median(x[0] for x in v);e=median(x[1] for x in v)
            o.append(f'{v[0][2].replace("vj_dspark_","").replace("vj_ds41_dspark_","").replace("@vram","")[:20]:20s}{b:7.1f}{e-b:6.1f}  ')
        print(f'{i:3d} '+' | '.join(o))
