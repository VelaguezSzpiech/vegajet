"""twocopies.py : what a permanent second copy of the three matrices costs: 1,211,105,280 bytes on cards 0 and 2 push experts out (every expert lies on all three cards). SIMULATED LRU of 236 slots on the
recorded routes of the prose text p12k, not used for choosing. Out go the experts on the cards that 12 other texts used least; choice by few texts = upper end, so a random choice stands beside it as a limit."""
import re,collections,numpy as np
P='/srv/dev/projects/ds41-iq1m/'; hot=np.zeros((40,384),bool)
for l in open(P+'dsdense/work/qual6/place/S315_draft240GiB.place'): a,b,_,h=l.split(); hot[int(a),int(b)]=h=='1'
per=26611507200/hot.sum(); out=int(np.ceil(1211105280/per)); cnt=np.zeros((40,384)); n=0
for l in open(P+'clprose/work/coldmem/cap/all.trace'):
    a=list(map(int,l.split()))
    if a[1]<40:
        n+=1
        for e in a[2:]: cnt[a[1],e]+=1
R=collections.defaultdict(dict)
for l in open(P+'clrace3/work/cards/routes_p12k.log',errors='replace'):
    k=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+)((?: \d+:\S+){6})',l)
    if k: L,r,nn,p=map(int,k.groups()[:4]); R[p+r].setdefault(L,[int(x.split(':')[0]) for x in k[5].split()])
ps=[p for p in sorted(R) if len(R[p])==40]; z=ps.index(12480)
def miss(h):
    c=collections.OrderedDict(); m=0
    for i,p in enumerate(ps):
        for L in range(40):
            for e in R[p][L]:
                if h[L,e]: continue
                if (L,e) in c: c.move_to_end((L,e)); continue
                m+=i>=z; c[L,e]=1
                if len(c)>236: c.popitem(False)
    return m/(len(ps)-z)
print(f'experts on the cards {hot.sum()}, {per/1e6:.2f} MB per card each, pushed out {out}; words written {len(ps)-z}'); t=miss(hot); print(f'today {t:.2f} RAM experts per word (MEASURED 3.39)')
def drop(ix): h=hot.copy(); h.ravel()[ix]=False; return miss(h)
H=np.flatnonzero(hot); o=H[np.lexsort((np.random.default_rng(1).random(len(H)),cnt.ravel()[H]))][:out]; a=drop(o); b=np.mean([drop(np.random.default_rng(s).choice(H,out,False)) for s in range(5)])
for name,x in(('least used',a),('random',b)): print(f'{name}: {x:.2f} per word, {x-t:+.2f} = {(x-t)*.218:+.2f} ms per word at 218 us each')
