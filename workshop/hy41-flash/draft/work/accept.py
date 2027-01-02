#!/usr/bin/env python3
"""accept.py LOG: accepted drafts of 3 at every position, distribution, and what a confidence threshold t would give (rounds behind each other, all start offsets)."""
import re,sys,collections
D=collections.OrderedDict()
for m in re.finditer(r'^DRAFT case=(\w+) a=(\d+) bonus=\d+ accepted=(\d) whole=(\d) us=(\d+) d=(.*)$',open(sys.argv[1]).read(),re.M):
    if m[4]=='1': D.setdefault(m[1],[]).append((int(m[3]),[float(x.split(':')[1]) for x in m[6].split(',')]))
def chain(v,t,cost):
    tok=us=0
    for s in range(4):
        i=s
        while i<len(v):
            n,c=v[i]; k=1; p=1
            for x in c:
                p*=x
                if p<t: break
                k+=1
            a=min(n,k-1); tok+=a+1; us+=cost[0]+cost[k]; i+=a+1
    return tok,us
for name,cost in (('forecast ffn 14:9 ms',[2700,7940,10636,12732,14943]),('goal',[1900,7940,8500,9000,9500])):
    print(name)
    for c,v in D.items():
        h=collections.Counter(n for n,_ in v)
        r=[(1e6*x/y,t,x) for t in (0.01,.1,.2,.3,.4,.5,.6,.7,.8,.9) for x,y in [chain(v,t,cost)]]
        b=max(r); print(f'{c:5} n={len(v)} mean {sum(n for n,_ in v)/len(v):.3f} hist {[h[i] for i in range(4)]} >=1,2,3 {[round(sum(n>=i for n,_ in v)/len(v),3) for i in (1,2,3)]} best t={b[1]} {b[0]:.0f} tok/s; t=.01 {r[0][0]:.0f} t=.5 {r[5][0]:.0f} t=.7 {r[7][0]:.0f}')
