"""slots1m_mix.py: (1) mixed slot sizes at every length with the 36 full slots and the lent ones (full size); victim as in ram_cache.hpp (smallest ordinary size that fits, or an older lent slot)
and as a plain LRU over every slot that fits. (2) least used residents give their place to slots; heat from the other texts, p12k not in it. SIMULATED counts x MEASURED times."""
import slots1m as S,slots1m_steps as Q,numpy as np,collections
kinds=Q.kinds; F=2.499
def run(rf,cls,lent,anyfit,mb=S.mb,hot=None):
    cls=sorted(cls); pools=[collections.OrderedDict() for _ in cls]+[collections.OrderedDict()]; size=[c for _,c in cls]+[lent]; z=[a for a,_ in cls]+[S.BIG]; o=len(cls); t=0;n=0;lo=hi=m=0.
    for on,r,s in rf:
        x=0
        for L in range(40):
            fit=[i for i in range(o) if z[i]>=mb[L]-1e-3]
            for k in s[L]:
                t+=1; h=next((p for p in pools if k in p),None)
                if h is not None: h[k]=t; h.move_to_end(k); continue
                x+=1; age=lambda i:0 if len(pools[i])<size[i] else next(iter(pools[i].values()))
                c=(fit if anyfit else fit[:1])+([o] if lent else []); i=min(c,key=age)
                if len(pools[i])>=size[i]: pools[i].popitem(False)
                pools[i][k]=t
        if on: n+=1; m+=x; lo+=x*Q.LOW[r]; hi+=x*Q.HIGH[r]
    return m/n,lo/n/1e3,hi/n/1e3
def show(name,r,b):
    print(f'{name:44} | '+' | '.join('%s %.2f gain %+.2f..%+.2f'%(k,np.mean([r[n][0] for n in r if S.kind(n)==k]),np.mean([b[n][1]-r[n][1] for n in r if S.kind(n)==k]),np.mean([b[n][2]-r[n][2] for n in r if S.kind(n)==k])) for k in kinds)+' | texts worse %d, by at most %.2f ms'%(sum(r[n][2]>b[n][2]+1e-9 for n in r),max(r[n][2]-b[n][2] for n in r)),flush=True)
RF={n:Q.refs(v,s,False) for n,(v,s) in S.T.items()}
for lent,where in((0,'1M'),(97,'512K'),(147,'256K'),(200,'12K')):
    b={n:run(RF[n],[(S.BIG,36)],lent,False) for n in RF}; show(f'{where} today 36+{lent}',b,b)
    show(f'{where} +29 full (existing setting)',{n:run(RF[n],[(S.BIG,65)],lent,False) for n in RF},b)
    for a in(False,True):
        show(f'{where} +53 of 2.5 MB, {"any that fits" if a else "victim as built"}',{n:run(RF[n],[(F,53),(S.BIG,36)],lent,a) for n in RF},b)
        show(f'{where} +30 of 2.5 +18 of 3.2, {"any that fits" if a else "victim as built"}',{n:run(RF[n],[(F,30),(3.195,18),(S.BIG,36)],lent,a) for n in RF},b)
print('== residents give their place, 1M, extra slots of 2.5 MB beside 36+53, any that fits; base 36 full slots')
heat=(sum(S.C.values())/len(S.C)+sum(S.B)/len(S.B)); b={n:run(RF[n],[(S.BIG,36)],0,False) for n in RF}; H0=S.H.copy()
order=sorted((heat[L,e]/S.siz[L],L,e) for L in range(40) for e in range(384) if H0[L,e])
for N in(0,100,200,400,800):
    H=H0.copy(); free=0.
    for _,L,e in order[:N]: H[L,e]=False; free+=S.siz[L]/3e6
    S.H[:]=H; R={n:Q.refs(v,s,False) for n,(v,s) in S.T.items()}; k=int(free/F); show(f'{N} fewer residents = {free:.0f} MB per card, +{k} slots',{n:run(R[n],[(F,53+k),(S.BIG,36)],0,True) for n in R},b)
S.H[:]=H0
