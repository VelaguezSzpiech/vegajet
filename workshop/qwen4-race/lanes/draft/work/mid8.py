"""DERIVED – sensitivity of midpoint allocations, not GPU benchmarks.
Use round-7 measured pairs to bound the launch penalty and actual slope.
Planner still uses historical fit: separate training assumptions and scoring.
"""
from roundsim import T, refresh, draft_ms, CAP
import random, statistics as stats

def simulate(n,penalty,slack=.005,opening=2.,cycles=500,seed=822):
    g=random.Random(seed+n); tokens=[0]*n; hist=[0.]*n; hit=[.8]*n
    ms=width=wide=swaps=0
    for step in range(cycles):
        bids=[];tests=[];depth=[0]*n
        for i in range(n):
            conf=(.42,.55,.72,.86,.96)[i%5]
            a=g.random();q=.97 if a<conf else .65 if a<conf+.55*(1-conf) else .32
            copy=g.random()<.025
            tests.append((copy,q,[g.random() for j in range(7)]))
            if copy:
                for j in range(1,8):bids.append((.93**j,i,j))
            elif q>=.5:bids.append((.65*q+.35*hit[i],i,1))
        bids.sort(key=lambda x:-x[0]);total=n;take=0
        def rate(w,t):return t/(T[n,w]+penalty*(w>32)+refresh(n,t,True))
        best=rate(n,n)
        for k,(p,i,j) in enumerate(bids[:CAP-n],1):
            total+=p;v=rate(n+k,total)
            if v>best:best=v;take=k
        for p,i,j in bids[:take]:depth[i]+=1
        total=n+sum(z[0] for z in bids[:take]);mean=sum(hist)/n
        if slack:
            for p,i,j in sorted(bids[take:],key=lambda b:hist[b[1]]):
                if j!=1 or hist[i]+1>=mean:continue
                donor=next(((r,x) for r,x,k in reversed(bids[:take]) if k==depth[x] and hist[x]>=mean),None)
                if not donor:break
                r,x=donor
                if rate(n+take,total+p-r)<(1-slack)*best:continue
                total+=p-r;depth[i]+=1;depth[x]-=1;swaps+=1
        assert sum(depth)==take
        num=n
        for i,(copy,q,draws) in enumerate(tests):
            a=0
            if not copy:hit[i]+=.10*((draws[0]<q)-hit[i])
            for j in range(depth[i]):
                if draws[j]>=(.93 if copy else q):break
                a+=1
            tokens[i]+=1+a;num+=a;hist[i]=.94*hist[i]+a
        m=n+take;wide+=m>32;width+=m
        ms+=.74*(T[n,m]+refresh(n,num,True))+opening*(m>32)
    return [round(x,3) for x in (1000*sum(tokens)/ms/n,1000*min(tokens)/ms,sum(tokens)/cycles/n,ms/cycles,width/cycles,wide/cycles,swaps/cycles)]
if __name__=='__main__':
    print('DERIVED n extra_price slack avg min tokens mean_ms rows p_wide swaps')
    for n in (20,24):
        for fee in (0,1,1.5,2.5,3.5):
            for slack in (0,.0025,.005,.01):print(n,fee,slack,*simulate(n,fee,slack))
        for opening in (0.,1.,3.):
            print('actual_penalty',opening,n,'base',simulate(n,0,0,opening),'fair',simulate(n,0,.005,opening),'priced',simulate(n,2.5,.005,opening))
