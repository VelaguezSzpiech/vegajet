"""DERIVED ablation with heterogeneous chats, conditional acceptance and hot copy bursts.
The frequency of strong suffixes is a sensitivity parameter, not inferred from MRI.
Unchanged baseline price; test schedule changes separately from the step model.
"""
import random,sys,statistics as st
from roundsim import T,refresh,draft_ms,CAP

def run(n,mode,copies=.025,iters=1000,tol=.005):
    rng=random.Random(700+n);issued=[0]*n;elapsed=0;rows=0;steps=0;wide=0;plain=0
    held=[[.8]*3 for _ in range(n)];calls=0;progress=[0.]*n
    for turn in range(iters):
        # Persistent heterogeneity across chats. Confident, borderline and vetoed proposals.
        draws=[]
        for i in range(n):
            good=(.38,.73,.85,.96,.99)[i%5]
            margin=[]
            for j in range(3):
                x=rng.random();margin.append(.97 if x<good else .65 if x<good+.55*(1-good) else .32)
            draws.append((rng.random()<copies,margin,[rng.random() for j in range(7)]))
        take=0;cost=0;active=[];bids=[];made=[0]*n;reach=[1]*n
        for i,(copy,qs,ok) in enumerate(draws):
            if copy:
                for j in range(1,2 if mode=='pair' else 8):bids.append((.93**j,i,j,True))
            else:active.append(i)
        layers=3 if mode=='old' else 1
        cap=n if mode in ('budget','pair','fair') else CAP-n
        for d in range(1,layers+1):
            if d>1:cost+=draft_ms(len(active));calls+=1
            for i in active:
                made[i]=d; q=draws[i][1][d-1]
                reach[i]*=(.65*q+.35*held[i][d-1]) if q>=.50 else 0
                if reach[i]:bids.append((reach[i],i,d,False))
            proj=bids.copy()
            for i in active:
                r=reach[i]
                for j in range(d+1,layers+1):
                    r*=held[i][j-1]
                    if r:proj.append((r,i,j,False))
            proj.sort(key=lambda t:(-t[0],not t[3]));best=n/(T[n,n]+draft_ms(n));take=0;total=n;extra=0;counts=[0]*4
            for j,(r,i,k,copy) in enumerate(proj[:cap],1):
                if k>d and not copy:
                    extra+=draft_ms(counts[k]+1)-(draft_ms(counts[k]) if counts[k] else 0);counts[k]+=1
                total+=r;rate=total/(T[n,n+j]+refresh(n,total,True)+extra)
                if rate>best:take=j;best=rate
            depth=[0]*n
            for _,i,_,_ in proj[:take]:depth[i]+=1
            active=[i for i in active if depth[i]>d]
            if not active:break
        if mode=='fair':
            tokens=n+sum(z[0] for z in proj[:take]);mean=sum(progress)/n
            for reach,i,j,cp in sorted(proj[take:],key=lambda b:progress[b[1]]):
                if j!=1 or progress[i]+1>=mean or depth[i]:continue
                if take<n:
                    if (tokens+reach)/(T[n,n+take+1]+refresh(n,tokens+reach,True))<best*(1-tol):continue
                    take+=1;tokens+=reach;depth[i]+=1
                else:
                    alt=[(r,k) for r,k,d,_ in proj if d>1 and depth[k]==d and progress[k]>=mean]
                    if not alt:break
                    r,k=min(alt)
                    if (tokens+reach-r)/(T[n,n+take]+refresh(n,tokens+reach-r,True))<best*(1-tol):continue
                    tokens+=reach-r;depth[i]+=1;depth[k]-=1
        accepted=0
        for i,(copy,qs,ok) in enumerate(draws):
            progress[i]*=.94
            issued[i]+=1
            for j in range(depth[i]+1):
                if j>=made[i] and not copy:break
                if j>=depth[i] and copy:break
                hit=ok[j]<(.93 if copy else qs[j]);
                if not copy:held[i][j]+=.10*(hit-held[i][j])
                if not hit or j==depth[i]:break
                issued[i]+=1;accepted+=1;progress[i]+=1
        elapsed+=T[n,n+take]+refresh(n,n+accepted,True)+cost
        steps+=1;rows+=n+take;wide+=n+take>2*n;plain+=take==0
    return tuple(round(x,3) for x in (1000*sum(issued)/elapsed/n,1000*min(issued)/elapsed,sum(issued)/n/steps,elapsed/steps,rows/steps,wide/steps,calls/steps,plain/steps))
if __name__=='__main__':
    print('DERIVED n copy_fraction policy avg/min tok/s tok/round ms rows over_2n_fraction extra_calls no_offers')
    for n in (16,20,24,30):
        for copies in (0,.025,.08):
            for mode in ('old','first','budget','pair','fair'):
                print(n,copies,mode,*run(n,mode,copies,500))
