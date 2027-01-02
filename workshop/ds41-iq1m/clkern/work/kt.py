#!/usr/bin/env python3
"""kt.py TRACE.tsv: median time per launch of every kernel inside the real step, launches per step and card, us per step on each card."""
import sys,collections,statistics as st
D=collections.defaultdict(list); steps=set()
for l in open(sys.argv[1]):
    p=l.split()
    if p[0]=='S': steps.add((p[1],p[2],p[3]))
    if p[0]=='D': D[(p[1],int(p[2]),p[4])].append((int(p[9])-int(p[8]))/100. if False else (int(p[9])-int(p[8])))
ns=len(steps) or 1; tot=collections.defaultdict(lambda:[None]*3)
for (s,r,k),v in D.items():
    if tot[k][r] is None: tot[k][r]=[]
    tot[k][r]+=v
print('steps',len(steps)); rows=[]
tick=float(sys.argv[2]) if len(sys.argv)>2 else 0.04
for k,v in tot.items():
    rows.append((max(sum(x)*tick/ns if x else 0 for x in v),k,[ (len(x)/ns,st.median(x)*tick,sum(x)*tick/ns) if x else (0,0,0) for x in v]))
for m,k,v in sorted(rows,reverse=True): print(f'{k[-34:]:34s}'+' | '.join(f'{a:5.1f}x {b:6.1f} = {c:7.0f}' for a,b,c in v))
