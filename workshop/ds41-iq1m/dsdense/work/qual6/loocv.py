#!/usr/bin/env python3
"""Leave-one-domain-out placement (fit other 5 domains) hit rate vs S302/S315 on held-out domain."""
import sys,collections
from pathlib import Path
R=Path('/srv/dev/projects/ds41-iq1m'); sys.path.insert(0,str(R/'main/src/tools'))
from ram_replay import sizes
OUT=Path('qual6/comb'); sz=sizes(str(R/'meta/iq1s_allocation.txt')); ALL=[(l,e) for l in range(40) for e in range(384)]
seg={x[0]:(int(x[1]),int(x[2])) for x in (l.split() for l in (OUT/'segments').read_text().splitlines())}
rows={}
for line in (OUT/'all.trace').open():
 a=list(map(int,line.split())); rows[(a[0],a[1])]=a[2:]
names=['code','maths','prose','thinking','german','tool-calls']; dom={}; cnt={}
for n in names:
 f,c=seg[n]; toks=[]; cc=collections.Counter()
 for p in range(c):
  tok=[rows[(f+p,l)] for l in range(40)]; toks.append(tok)
  for ids in tok:
   for e in ids: cc[l if False else 0] # placeholder
 # count properly
 for tok in toks:
  for l,ids in enumerate(tok):
   for e in ids: cc[l,e]+=1
 dom[n]=toks; cnt[n]=cc
def load(p):
 d={}
 for x in open(p): l,e,b,h=x.split(); d[int(l),int(e)]=int(h)
 return d
def hb(p): return sum(sz[l] for (l,e),v in p.items() if v)
S302=load(R/'iq1s/work/place/S302.place'); S315=load(R/'iq1s/work/place/S315.place')
cap=hb(S315)-3*2_400_000_000
def build(c):
 hot=set(); room=c
 for k in sorted(ALL,key=lambda k:(-cc[k],k)):
  if sz[k[0]]<=room: hot.add(k); room-=sz[k[0]]
 return {k:int(k in hot) for k in ALL}
def outside(pl,toks):
 p=m=0
 for tok in toks:
  for l,ids in enumerate(tok):
   for e in ids: p+=1; m+=not pl[l,e]
 return 100*m/p
print('held-out domain | LOOCV_draft outside% | S302 outside% | S315 outside% | experts LOOCV')
for n in names:
 cc=collections.Counter()
 for d in names:
  if d!=n: cc.update(cnt[d])
 pl=build(cap)
 print(f'{n:10s} {outside(pl,dom[n]):8.2f} {outside(S302,dom[n]):8.2f} {outside(S315,dom[n]):8.2f} {sum(pl.values())}')
