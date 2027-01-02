"""left.py POS new|old : memory on the cards that a step of n rows reads before it has written it itself, although some step (1 to 6 rows, even or odd place) writes it: only there can a rejected row leave anything behind"""
import sys
pos=int(sys.argv[1]); v=sys.argv[2]; D='/srv/dev-bulk/builds/ds41-iq1m-clctx/left2/'
def rng(s): return [] if s=='-' else [tuple(int(z,16) for z in x.split(':')[1].split('-')) for x in s.split(',')]
class Set:                       # disjoint sorted ranges
    def __init__(s): s.r=[]
    def add(s,a,b):
        out=[]
        for x,y in s.r:
            if y<a or x>b: out.append((x,y))
            else: a=min(a,x); b=max(b,y)
        out.append((a,b)); out.sort(); s.r=out
    def minus(s,a,b):            # parts of a..b that are not in the set
        o=[]
        for x,y in s.r:
            if y<=a or x>=b: continue
            if x>a: o.append((a,x))
            a=y
            if a>=b: break
        if a<b: o.append((a,b))
        return o
    def cut(s,a,b): return [(max(a,x),min(b,y)) for x,y in s.r if x<b and y>a]
steps={}
for p in (pos,pos+1):
    for m in range(1,7):
        L=[l.rstrip('\n').split('\t') for l in open(f'{D}{p}.{m}.{v}.tsv')]; steps[p,m]=[(c[0],c[1],rng(c[5]),rng(c[6])) for c in L if c[0]!='host']
wrote=Set(); by=[]
for k,L in steps.items():
    for q,n,r,w in L:
        for a,b in w:
            if a<0x7f0000000000: wrote.add(a,b); by.append((a,b,n,k))
res={}
for (p,m),L in steps.items():
    own=Set()
    for q,n,r,w in L:
        for a,b in r:
            if a>=0x7f0000000000: continue
            for x,y in own.minus(a,b):
                for s,t in wrote.cut(x,y): res.setdefault((n,s,t),[]).append((p-pos,m))
        for a,b in w:
            if a<0x7f0000000000: own.add(a,b)
print(f'{pos} {v}: {len(steps)} steps, {sum(len(x) for x in steps.values())} launches, places read before the own write: {len(res)}')
g={}
for (n,s,t),k in res.items():
    ws=sorted({x[2] for x in by if x[0]<t and x[1]>s}); g.setdefault((n,t-s,tuple(ws)),[]).append((s,k))
for (n,size,ws),x in sorted(g.items(),key=lambda z:-len(z[1])): print(f'  {n} reads {size} bytes at {len(x)} places from {min(a for a,_ in x):x}, written by {",".join(ws)[:90]}; steps (odd,rows) {sorted(set(z for _,k in x for z in k))[:7]}')
