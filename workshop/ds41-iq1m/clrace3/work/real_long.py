"""real_long.py: RAM experts per one-row step on recorded REAL routes (Python/C code and prose of 2,000 consecutive words, qualfast), LRU cache of the engine, by free slots. DERIVED count, no timing.
First 300 steps of a text are warm-up. Also: the 12 short held-out texts used by early_sim.py."""
import sys,collections; import numpy as np
R='/srv/dev/projects/ds41-iq1m/'
def hot(f):
    h=np.zeros((40,384),bool)
    for l in open(f): a,b,_,x=l.split()[:4]; h[int(a),int(b)]=x=='1'
    return h
def load(d):
    T=collections.defaultdict(dict)
    for l in open(d+'/all.trace'): a=list(map(int,l.split())); T[a[0]][a[1]]=a[2:]
    return T,[(x[0],int(x[1]),int(x[2])) for x in (l.split() for l in open(d+'/segments'))]
P315=R+'dsdense/work/qual6/place/S315_draft240GiB.place'; H=hot(P315); print('resident',H.sum())
def run(T,s,k,slots,skip):
    c=collections.OrderedDict(); m=n=u=0
    for p in range(k):
        for L in range(40):
            for e in T[s+p][L]:
                if H[L,e]: continue
                u+=p>=skip
                if (L,e) in c: c.move_to_end((L,e)); continue
                m+=p>=skip; c[L,e]=1
                if len(c)>slots: c.popitem(False)
        n+=p>=skip
    return m/n,u/n
for name,d,skip in (('long',R+'iq1s/work/qualfast',300),('short',R+'clprose/work/coldmem/cap',16)):
    T,seg=load(d)
    for g,s,k in seg:
        if k<64: continue
        r=[run(T,s,k,z,min(skip,k//4)) for z in (236,186,136,86,36)]
        print(name,g,k,'cold uses per step %.1f; RAM experts per step at 236/186/136/86/36 slots:'%r[0][1],' '.join('%.2f'%x[0] for x in r),flush=True)
