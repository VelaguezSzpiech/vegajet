"""order.py LIST DUMP|- SECONDS   random search over order and 256-byte pads for the fewest lines fetched by a step (real launch list)"""
import sys,random,time
from ic import *
def fast(L,at,ways=4):
    # stack distance per set, second step
    c=[[] for _ in range(128)]; m=0
    for rnd in(0,1):
        for k in L:
            a=at[k]//64; b=(at[k]+SZ[k]-1)//64
            for x in range(a,b+1):
                s=c[x&127]
                if x in s: s.remove(x)
                else:
                    if rnd: m+=1
                    if len(s)>=ways: s.pop(0)
                s.append(x)
    return m
lst,dump,sec=sys.argv[1],sys.argv[2],float(sys.argv[3]); it=pack(lst); full=[k for _,k,_ in launches(dump)]
if any(k not in {i[0] for i in it} for k in full): raise SystemExit('list and dump differ: '+str({k for k in full}-{i[0] for i in it}))
lay=[(l,k) for l,k,_ in launches(dump)]; short=[k for l,k in lay if l in(23,24,25)]        # two window layers and a sparse one stand for the step in the search
rng=random.Random(1); at,_=layout(it); best=(fast(short,at),it,{}); print('today, whole step',fast(full,at),'of',sum((SZ[k]+63)//64 for k in full),flush=True)
t=time.time(); cur=best; T=20.; n=0
while time.time()-t<sec:
    i2=list(cur[1]); p=dict(cur[2]); r=rng.random()
    if r<.4: a,b=rng.sample(range(len(i2)),2); i2[a],i2[b]=i2[b],i2[a]
    elif r<.6: x=i2.pop(rng.randrange(len(i2))); i2.insert(rng.randrange(len(i2)+1),x)
    else: p[rng.choice(i2)[0]]=256*rng.randrange(32)
    at,_=layout(i2,pad=p); v=fast(short,at); n+=1
    if v<=cur[0] or rng.random()<2.718**((cur[0]-v)/T): cur=(v,i2,p)
    if v<best[0]: best=(v,i2,p)
    T=max(1.,20*(1-(time.time()-t)/sec))
at,end=layout(best[1],pad=best[2]); print(n,'tries; best, whole step',fast(full,at),'image',end); print('pads',{k[8:]:v for k,v in best[2].items() if v}); print('order',' '.join(k[8:] for k,_,_ in best[1]))
for k in('vj_hy41_q8s_one_l16','vj_hy41_lin_in4_t','vj_hy41_q8s_val_t','vj_hy41_site4_send64_mix'):
    pass
