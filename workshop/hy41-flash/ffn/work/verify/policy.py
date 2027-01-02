#!/usr/bin/env python3
"""Which drafts per pass give the most emitted tokens per time. Acceptance MEASURED on the CPU reference (exact drafts) or by replaying a text of the model;
every tok/s here is DERIVED = those tokens / (C(k) + draft). Only text the model wrote is judged; the prompt is only searched for matches.
Rule: value of a round = expected tokens - rate * time; rate and chances come from the OTHER texts (leave one out)."""
import numpy as np, sys, re
D='/srv/dev-bulk/builds/hy41/'; HERE='/srv/dev/projects/hy41-flash/'
SRC={'en':('ref/golden/exact/draft_en',31),'code':('ref/golden/exact/draft_code',33),'tool':('ffn/golden/new/draft_tool',220),'de':('ffn/golden/new/draft_de',38)}
PLAIN=7.64; DRAFT=1.48; HOST=.05                       # ms, MEASURED (spec1h); HOST = host before the draft
NMAX=16
def match(t,a,nmin=1):
    """longest suffix of t[0..a] that occurs earlier; latest place wins. Returns (length, start of what follows)"""
    best=(0,0)
    for e in range(a-1,-1,-1):
        n=0
        while n<NMAX and n<=e and t[e-n]==t[a-n]: n+=1
        if n>best[0]: best=(n,e+1)
        if best[0]==NMAX: break
    return best if best[0]>=nmin else (0,0)
def follow(t,a,p,m):
    out=[]
    for i in range(m): out.append(t[p+i] if p+i<=a else out[p+i-a-1])   # may run over the end into its own drafts
    return out
class Text: pass
def load():
    T={}
    for n,(p,P) in SRC.items():
        x=Text(); x.t=[int(v) for v in np.load(D+p+'/tokens.npy').ravel()]; x.P=P
        z=np.load(HERE+f'ffn/work/verify/accept-draft_{n}.npz'); g=z['anchors']>=P-1
        x.A=[int(v) for v in z['anchors'][g]]; x.ok=dict(zip(x.A,np.cumprod(z['tokens'][g]==z['truth'][g],1).astype(int))); x.conf=dict(zip(x.A,z['conf'][g]))
        assert all(list(z['truth'][g][j])[:len(x.t[a+1:a+8])]==x.t[a+1:a+8] for j,a in enumerate(x.A)) and x.A==list(range(x.A[0],x.A[-1]+1)); T[n]=x
    for x in T.values(): prep(x)
    return T
def prep(x):
    x.m={}; x.run={}
    for a in x.A:
        n,p=match(x.t,a); x.m[a]=n; f=follow(x.t,a,p,7) if n else []
        r=0
        while r<len(f) and a+1+r<len(x.t) and f[r]==x.t[a+1+r]: r+=1
        x.run[a]=r
def bucket(n): return 0 if n==0 else 1 if n==1 else 2 if n==2 else 3 if n<=4 else 4 if n<=7 else 5
lg=lambda p:np.log(np.clip(p,.01,.99)/(1-np.clip(p,.01,.99)))
def fit(X):
    """P(draft i right | those before right) = logistic(a + b logit(conf)); match: chance of a run >= s per length class, 2 extra observations at the pooled chance"""
    F=[];Y=[]
    for x in X:
        for a in x.A:
            for i in range(3):
                if i and not x.ok[a][i-1]: break
                F.append((1,lg(x.conf[a][i]))); Y.append(x.ok[a][i])
    F=np.array(F);Y=np.array(Y);w=np.array([0.,1.])
    for _ in range(30):
        p=1/(1+np.exp(-F@w)); w+=.7*np.linalg.solve((F.T*(p*(1-p)))@F+np.eye(2),F.T@(Y-p)-(w-[0,1]))      # prior of weight 1 at (0, 1)
    S=np.zeros((6,8));N=np.zeros(6)
    for x in X:
        for a in x.A: b=bucket(x.m[a]); N[b]+=1; S[b]+=[x.run[a]>=s for s in range(8)]
    pool=S[1:].sum(0)/max(1,N[1:].sum()); M=(S+2*pool)/(N[:,None]+2); M[0]=0; M[:,0]=1
    return w,M
def reach(w,c): return np.cumprod(1/(1+np.exp(-(w[0]+w[1]*lg(np.asarray(c[:3]))))))
def play(X,choose,C,dr,off=8):
    """choose(x,a) -> (kind, L): kind 'p' plain, 'd' draft model, 'm' match. Returns tokens, ms, rounds, counts"""
    tok=ms=rounds=0; cnt={}
    for x in X:
        for o in range(off):
            a=x.A[0]+o
            while a<=x.A[-1]:
                k,L=choose(x,a); got=0 if L==0 else int(min(x.run[a],L)) if k=='m' else int(x.ok[a][:L].sum())
                ms+=(dr if k=='d' else 0)+(PLAIN0 if L==0 else C[L+1]); tok+=got+1; rounds+=1; a+=got+1
                key=(k,L); cnt[key]=cnt.get(key,0)+1
    return tok,ms,rounds,cnt
PLAIN0=PLAIN
def adaptive(train,C,dr,K,use):
    """policy learnt on train; use: set of 'd','m'. K = most rows. The draft model gives 3 drafts at most."""
    w,M=fit(train); lam=1/PLAIN0
    CD=np.array([PLAIN0]+[C[l+1] for l in range(1,min(K,4))]); CM=np.array([PLAIN0]+[C[l+1] for l in range(1,K)])
    R={id(x):{a:np.concatenate([[1],1+np.cumsum(reach(w,x.conf[a]))])[:len(CD)] for a in x.A} for x in train}
    mt=1+np.concatenate([np.zeros((6,1)),np.cumsum(M[:,1:K],1)],1)
    for _ in range(12):
        vd=np.mean([(r-lam*CD).max() for q in R.values() for r in q.values()])-lam*dr if 'd' in use else -9
        def choose(x,a,lam=lam,vd=vd):
            v=mt[bucket(x.m[a])]-lam*CM; Lm=int(v.argmax()) if 'm' in use and x.m[a] else 0
            vm=v[Lm] if Lm else -9; vp=1-lam*PLAIN0
            if vm>=max(vd,vp): return 'm',Lm
            if vp>=vd: return 'p',0
            r=R[id(x)][a] if id(x) in R else np.concatenate([[1],1+np.cumsum(reach(w,x.conf[a]))])[:len(CD)]
            return 'd',int((r-lam*CD).argmax())
        t,m,_,_=play(train,choose,C,dr,4)
        if abs(t/m-lam)<1e-6: break
        lam=t/m
    return choose
def own(train,C,dr,K,use,base=None):
    """adaptive, plus what this text has shown so far: accepted against expected drafts (prior weight 8). If drafting is then worth less than a plain step: 8 plain steps, then one try."""
    w,M=fit(train); f=adaptive(train,C,dr,K,use); t,m,_,_=play(train,f,C,dr,4); lam=t/m; st={}
    CD=np.array([PLAIN0]+[C[l+1] for l in range(1,min(K,4))]); CM=np.array([PLAIN0]+[C[l+1] for l in range(1,K)]); mt=1+np.concatenate([np.zeros((6,1)),np.cumsum(M[:,1:K],1)],1)
    def choose(x,a):
        s=st.get('s')
        if s is None or a<s['a']: s=st['s']=dict(a=a,exp=8.,obs=8.,v=None,wait=0)           # new start: forget
        s['a']=a; g=min(1.3,s['obs']/s['exp']); vp=1-lam*PLAIN0
        if 'm' in use and x.m[a]:
            v=mt[bucket(x.m[a])]-lam*CM; L=int(v.argmax())
            if L and v[L]>=max(vp,s['v'] if s['v'] is not None else vp+.3): return 'm',L
        if s['wait']>0: s['wait']-=1; return 'p',0
        q=np.minimum(1,reach(w,x.conf[a])[:len(CD)-1]*g**np.arange(1,len(CD))); r=1+np.concatenate([[0],np.cumsum(q)])-lam*CD; L=int(r.argmax())
        s['v']=(r.max()-lam*dr) if s['v'] is None else .8*s['v']+.2*(r.max()-lam*dr)
        e=reach(w,x.conf[a])[:max(L,1)]; s['exp']+=float(e.sum()); s['obs']+=float(x.ok[a][:max(L,1)].sum()) if L else float(e.sum())   # only drafts that were checked count
        if s['v']<vp: s['wait']=8; s['v']=None
        return 'd',L
    return choose
def policies(T,n,C,dr,Kmax=8):
    x=[T[n]]; tr=[T[o] for o in T if o!=n]; out={}
    P={'plain':lambda x,a:('p',0)}
    for k in (2,3,4): P[f'fixed k={k}']=lambda x,a,k=k:('d',k-1)
    best=max([i/20 for i in range(4,20)],key=lambda th:(lambda r:r[0]/r[1])(play(tr,thr(th),C,dr,4))); P['threshold']=thr(best)
    P['adaptive']=adaptive(tr,C,dr,4,{'d'}); P['adaptive + own text']=own(tr,C,dr,4,{'d'}); P['match + draft + own, 4 rows']=own(tr,C,dr,4,{'d','m'}); P['match only, 4 rows']=adaptive(tr,C,dr,4,{'m'}); P['match + draft, 4 rows']=adaptive(tr,C,dr,4,{'d','m'})
    for K in (6,8):
        if K<=Kmax: P[f'match only, {K} rows']=adaptive(tr,C,dr,K,{'m'}); P[f'match + draft, {K} rows']=adaptive(tr,C,dr,K,{'d','m'})
    return {q:play(x,f,C,dr) for q,f in P.items()}
def thr(th): return lambda x,a:('d',int((np.cumprod(x.conf[a][:3])>=th).sum()))

import json
U=json.load(open(HERE+'ffn/work/verify/unions.json'))['draft_en:30-300']; u=lambda k:U[str(k)]/16
floor=lambda k:(5309-2246+2246/u(4)*u(k))/1e3                          # reads only, launches.py short: experts 1417+829 us at k = 4
CURVES={'today':({1:7.64,2:11.8,3:16.2,4:20.25,5:24.4,6:28.5,7:32.6,8:36.7},'1 to 4 MEASURED spec1h, 5 to 8 ESTIMATE +4.1 a row'),
 'plan':({1:7.64,2:11.17,3:13.65,4:16.72,5:19.5,6:22.3,7:25.1,8:27.9},'plan.py short, 5 to 8 ESTIMATE +2.8 a row'),
 'plan 15.3':({1:7.64,**{k:7.64+(v-7.64)*(15.3-7.64)/(16.72-7.64) for k,v in {2:11.17,3:13.65,4:16.72,5:19.5,6:22.3,7:25.1,8:27.9}.items()}},'same shape, 15.3 at k = 4'),
 'floor x 1.5':({k:1.5*floor(k) for k in range(1,9)},'reads at 862 GB/s x 1.5, plain step too')}
def line(m,c1=7.64): return {k:c1+m*(k-1) for k in range(1,9)}
if __name__=='__main__':
    T=load(); dr=DRAFT+HOST
    for name,(C,note) in CURVES.items():
        PLAIN0=C[1]; R={n:policies(T,n,C,dr) for n in T}
        print(f"\n{name}: C(k) ms "+' '.join(f'{k}:{C[k]:.2f}' for k in C)+f' ({note}); most possible with draft at k=4, all right: {4e3/(C[4]+dr):.0f}, match {4e3/C[4]:.0f}')
        print('| policy | '+' | '.join(T)+' | mean |\n|'+'---|'*(len(T)+2))
        for q in R['en']:
            v=[1e3*R[n][q][0]/R[n][q][1] for n in T]; print(f'| {q} | '+' | '.join(f'{x:.0f} ({R[n][q][0]/R[n][q][2]:.2f})' for x,n in zip(v,T))+f' | {len(v)/sum(1/x for x in v):.0f} |')
    PLAIN0=PLAIN
    print('\nC(4) in ms at which a policy reaches 250 tok/s; C(k) = 7.64 + m (k - 1), plain step unchanged; in brackets the tok/s if further rows were free (m = 0)')
    names=['fixed k=2','fixed k=3','fixed k=4','threshold','adaptive','adaptive + own text','match + draft, 4 rows','match + draft, 6 rows','match + draft, 8 rows']
    print('| policy | '+' | '.join(T)+' |\n|'+'---|'*(len(T)+1)); best={n:{} for n in T}
    sp=lambda n,q,m:(lambda r:1e3*r[0]/r[1])(policies(T,n,line(m),dr,8)[q])
    for n in T:
        grid=[i*.1 for i in range(0,31)]; res=[{q:1e3*r[0]/r[1] for q,r in policies(T,n,line(m),dr).items()} for m in grid]
        for q in names:
            ok=[m for m,r in zip(grid,res) if r[q]>=250]; best[n][q]=(max(ok) if ok else None,res[0][q])
    for q in names: print(f'| {q} | '+' | '.join((f'{7.64+3*b[0]:.1f}' if b[0] is not None else 'not reachable')+f' ({b[1]:.0f})' for b in (best[n][q] for n in T))+' |')
