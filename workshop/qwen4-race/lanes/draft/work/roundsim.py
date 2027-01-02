"""DERIVED, no hardware. Fit 118K timing and compare fixed with margin-aware MTP.
Use OPENBLAS_NUM_THREADS=1 nice -n19 python3 work/roundsim.py
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import collections, csv, random
import numpy as np

root=Path(__file__).resolve().parents[3]/'swarm/mri'
CAP=96

def records(file):
    with open(root/(file+'.csv')) as f:
        yield from csv.DictReader(f)

def unique(rows):
    # No expert IDs in MRI. Independent top-8 draws; count loads per plan window.
    full,tail=divmod(rows,32)
    occ=lambda r:256*(1-(1-8/256)**r)
    return full*occ(32)+occ(tail)

def fit(design=None):
    groups=collections.defaultdict(lambda:np.zeros(5))
    for r in records('trace_launches'):
        if r['context']!='118K' or r['kernel']!='vj_q4_mtp_add_streams' or r['card']!='0': continue
        g=groups[r['chats'],r['drafts']]
        at=2 if r['layer']=='40' else 0
        g[at]+=float(r['launches']);g[at+1]+=float(r['launches'])*float(r['groups'])/32
    for r in records('trace_layers'):
        if r['context']=='118K' and r['layer']=='40':
            groups[r['chats'],r['drafts']][4]+=float(r['critical_path_us'])/1000
    trunk=[];layer=[]
    for r in records('steps'):
        if r['log']!='mri_long' or r['profiled']!='False':continue
        _,rows,n,dr,cost=groups[r['chats'],r['drafts']];c=int(r['chats'])
        # Plain width is known. Recent MRI exports use raw_inputs instead
        # of mtp_add_streams and no longer contain the old plain launch.
        if r['drafts']=='0': rows,n,dr,cost=c,0,0,0
        elif rows<c or not n or not dr or not cost: raise ValueError('incomplete verification shape '+str(r))
        trunk.append([1,rows,c,unique(rows),int(rows>c),float(r['ms'])-cost])
        if design is not None: design[r['chats'],r['drafts']]=trunk[-1]
        if n:layer.append([n,dr,cost])
    def ols(data):
        x,y=np.array(data)[:,:-1],np.array(data)[:,-1]
        coeff=np.linalg.lstsq(x,y,rcond=None)[0];err=x@coeff-y
        print('DERIVED n=%d coeff'%len(y),coeff.round(7),'train RMSE %.3f ms max %.3f ms'%(np.mean(err**2)**.5,max(abs(err))))
        return coeff.tolist()
    return ols(trunk),ols(layer)

(base,row,chat,expert,check),(launch,drow)=fit()
def step_ms(r,c,u):return base+row*r+chat*c+expert*u+check*(r>c)
def draft_ms(r):return launch+drow*r
T={(c,r):step_ms(r,c,unique(r)) for c in (16,20,24,30) for r in range(c,CAP+1)}

def refresh(c,total,tails):
    return draft_ms(c)+.0171947*(total-c) if tails else draft_ms(total)

def plan(bids,c,made,tails=False):
    # No copies in this synthetic experiment. With MTP enabled the first refresh
    # is mandatory even if no draft is worth verifying. Further steps are optional.
    tokens=c;extra=0;seen=set();best=c/(T[c,c]+draft_ms(c));take=0
    ordered=sorted(bids,key=lambda x:-x[0])[:CAP-c]
    for j,(reach,i,d) in enumerate(ordered,1):
        if d>made:extra+=drow+(0 if d in seen else launch);seen.add(d)
        tokens+=reach
        rate=tokens/(T[c,c+j]+refresh(c,tokens,tails)+extra)
        if rate>best:take=j;best=rate
    sizes=[0]*c
    for _,i,_ in ordered[:take]: sizes[i]+=1
    return sizes

def simulate(c,p,depth,rounds=1200,tails=False,flat=False,guard=False,cap=3,stats=None):
    rng=random.Random(310+c);total=[0]*c;elapsed=0
    held=[[.8]*3 for _ in range(c)]
    # Mix two calibrated margin bins to achieve requested unconditional acceptance.
    lo,hi=.32,.97
    chances=p if isinstance(p,list) else [p]*c
    high=[(prob-lo)/(hi-lo) for prob in chances]
    if flat:lo=hi=p;high=[1]*c  # no confidence signal, same conditional acceptance
    hits=[40*lo,40*hi];seen=[40,40]
    guard=guard and depth is None
    retire=False;previous=c;trial_time=trial_tokens=0
    for turn in range(rounds):
        if retire:
            total=[v+rounds-turn for v in total];elapsed+=T[c,c]*(rounds-turn);break
        cases=[[(int(rng.random()<high[i]),rng.random()) for _ in range(3)] for i in range(c)]
        extra=0
        if depth is not None:
            # Rotate any shortfall rather than favoring low-numbered chats.
            k=[min(depth,(CAP-c+(turn+i)%c)//c) for i in range(c)]
            for d in range(2,depth+1):
                n=sum(j>=d for j in k)
                if n:extra+=draft_ms(n)
            made=k
        else:
            made=[0]*c;active=range(c);reach=[1]*c;bids=[]
            for d in range(1,cap+1):
                if d>1:extra+=draft_ms(len(active))
                for i in active:
                    made[i]=d;z=cases[i][d-1][0];q=hits[z]/seen[z]
                    reach[i]*=(.65*q+.35*held[i][d-1]) if q>=.5 else 0
                    if reach[i]:bids.append((reach[i],i,d))
                proj=bids.copy()
                for i in active:
                    r=reach[i]
                    for j in range(d+1,cap+1):
                        r*=held[i][j-1]
                        if r:proj.append((r,i,j))
                k=plan(proj,c,d,tails);active=[i for i in active if k[i]>d]
                if not active:break
        # No timing jitter here: the median of three plain steps is T[c,c].
        # Proposals for the plain samples are discarded but still cost time.
        if guard and turn<3:k=[0]*c
        emitted=c
        for i in range(c):
            total[i]+=1
            for j in range(min(made[i],k[i]+1)):
                z,v=cases[i][j];ok=v<(hi if z else lo)
                held[i][j]+=.10*(ok-held[i][j]);hits[z]=.995*hits[z]+ok;seen[z]=.995*seen[z]+1
                if not ok or j==k[i]:break
                total[i]+=1;emitted+=1
        if guard:
            dt=T[c,c+sum(k)]+(extra+refresh(c,previous,tails) if turn else 0)
            previous=emitted;elapsed+=dt
            if turn>=3:
                trial_time+=dt;trial_tokens+=emitted
                if (turn-2)%6==0:
                    retire=trial_tokens*T[c,c]<trial_time*c
                    trial_time=trial_tokens=0
        else:
            elapsed+=T[c,c+sum(k)]+extra+(refresh(c,emitted,tails) if depth!=0 else 0)
    if stats is not None:stats.update(avg=1000*sum(total)/elapsed/c,slow=1000*min(total)/elapsed,issued=sum(total)/rounds/c,ms=elapsed/rounds)
    return '%.2f/%.2f'%(1000*sum(total)/elapsed/c,1000*min(total)/elapsed)

if __name__=='__main__':
    tails=bool(os.getenv('VJ_Q4_MTP_TAILS'))
    flat=bool(os.getenv('NO_SIGNAL'))
    guard=not os.getenv('VJ_Q4_DRAFT_TRIAL')
    print('DERIVED tok/s avg/min : chats p fixed0 fixed1 fixed2 fixed3 load', 'tails' if tails else 'full', 'flat' if flat else 'calibrated', 'guard' if guard else 'trial')
    for c in (16,20,24,30):
        for p in (.50,.65,.80):print(c,p,*(simulate(c,p,d,tails=tails,flat=flat,guard=guard) for d in (0,1,2,3,None)))
