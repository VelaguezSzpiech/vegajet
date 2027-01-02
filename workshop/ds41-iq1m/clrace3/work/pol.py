"""Policies on recorded drafts. All fits leave the judged text out. Verdict numbers are therefore held out.
modes: plain rule (fresh or skip), +tail (reuse of an old draft), +par (body beside every step at extra cost P), +drop (rows after a wrong one leave at layer fraction f, verdict perfect)."""
import torch,numpy as np,itertools,sys
from ceil import *
R=torch.load('../../accept/work/cache/all16_recycle.pt',weights_only=False)
NM=list(T); sig=lambda x:1/(1+np.exp(-np.clip(x,-30,30))); lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
def fit(X,y,l2=1e-3):
    mu,sd=X.mean(0),X.std(0)+1e-6; Z=np.c_[np.ones(len(X)),(X-mu)/sd]; w=np.zeros(Z.shape[1])
    for _ in range(25):
        p=sig(Z@w); H=(Z*(p*(1-p))[:,None]).T@Z+l2*len(X)*np.eye(len(w)); w-=np.linalg.solve(H,Z.T@(p-y)+l2*len(X)*np.r_[0,w[1:]])
    return lambda X:sig(np.c_[np.ones(len(X)),(X-mu)/sd]@w)
def raw(n,e): # features [A-e,5-e,F], right [.,.]
    t=T[n]; th=t['ids'][t['a'][:,None]+np.arange(1,6)]
    if e==0:
        c,p1,m,ids=t['lin_conf'],np.exp(t['lin_val'][:,:,0]-t['lin_lse']),t['lin_val'][:,:,0]-t['lin_val'][:,:,1],t['lin_id'][:,:,0]
    else: r=R[n][e]; c,p1,m,ids=r['conf'],r['p1'],r['margin'],r['ids']
    ok=ids==th[e:,:5-e] if e else ids==th
    s=np.broadcast_to(np.arange(5-e,dtype=float),c.shape)
    return np.stack([lg(c),lg(p1),m,s],-1),ok
F={(n,e):raw(n,e) for n in NM for e in range(5)}
def reach(ok): return np.c_[np.ones(len(ok),bool),np.cumprod(ok,1).astype(bool)[:,:-1]]
P={}
def fits(group):
    for n in NM:
        oth=[m for m in NM if m!=n]
        for e in range(5):
            X=np.concatenate([F[m,e][0][reach(F[m,e][1])] for m in oth]); y=np.concatenate([F[m,e][1][reach(F[m,e][1])] for m in oth]).astype(float)
            f=fit(X,y); P[n,e]=np.stack([f(F[n,e][0][:,j]) for j in range(5-e)],1)
fits(None)
def util(p,V,lam,drop=None): # best gain over the raw step
    q=np.cumprod(p,1); best=np.zeros(len(p)); k=np.zeros(len(p),int); ex=np.zeros(len(p))
    for j in range(p.shape[1]):
        ex=ex+q[:,j]; c=V[j+2] if drop is None else drop*V[j+2]+(1-drop)*(sum((q[:,i-1] if i else 1.)*(1-p[:,i])*V[i+1] for i in range(j+1))+q[:,j]*V[j+2])
        u=ex-lam*(c-V[1]); m=u>best; best[m]=u[m]; k[m]=j+1
    return best,k
def ridge(X,y):
    Z=np.c_[np.ones(len(X)),X]; w=np.linalg.solve(Z.T@Z+1e-2*len(X)*np.eye(Z.shape[1]),Z.T@y); return lambda X:np.c_[np.ones(len(X)),X]@w
def feats(n,e):
    p=P[n,e]; q=np.cumprod(p,1); return np.c_[q[:,0],q[:,min(1,q.shape[1]-1)],q.sum(1),q[:,0]**2]
def run(G,V,B,C,tail=False,par=None,drop=None,lam0=None,Br=.15,depthmax=5):
    """sequential replay; lam found per judged text from the other texts of the group (fixpoint)"""
    def play(n,lam,gf):
        A_=len(T[n]['a']); i=ms=tok=0; body=-99; st=dict(fresh=0,tail=0,raw=0,steps=0); U,K=util(P[n,0],V,lam,drop)
        TU={e:util(P[n,e],V,lam,drop) for e in range(1,5)}; gv={e:gf[e](feats(n,e)) for e in range(1,5)}
        while i<A_:
            e=i-body; k=0; c=0.; src=0
            fv=gf[0] if not 1<=e<=4 else gv[e][i-e]   # expected fresh gain
            tu,tk=(TU[e][0][i-e],TU[e][1][i-e]) if (tail or par is not None) and 1<=e<=4 else (0.,0)
            tu-=lam*Br if tk else 0
            if fv-lam*B>max(tu,0): src=1; body=i; k=K[i]; c+=B; st['fresh']+=1
            elif tk and tu>0: src=2; k=tk; c+=Br; st['tail']+=1
            else: st['raw']+=1
            ok=F[n,0][1][i] if src==1 else F[n,e][1][i-e] if src==2 else []
            g=1
            for j in range(k):
                if not ok[j]: break
                g+=1
            c+=C+(V[k+1] if drop is None else drop*V[k+1]+(1-drop)*V[g])
            if par is not None and src!=1: body=i; c+=par
            ms+=c; i+=g; tok+=g; st['steps']+=1
        return tok,ms,st
    def group(ns,lam):
        U={n:util(P[n,0],V,lam,drop)[0] for n in ns}; gf={0:float(np.mean(np.concatenate(list(U.values()))))}
        for e in range(1,5): gf[e]=ridge(np.concatenate([feats(n,e) for n in ns]),np.concatenate([U[n][e:] for n in ns]))
        return gf
    tt=mm=0; S={}; per={}
    for n in G:
        oth=[m for m in G if m!=n]; lam=1/V[1]
        for _ in range(4):
            gf=group(oth,lam); r=[play(m,lam,gf) for m in oth]; lam=sum(a for a,_,_ in r)/sum(b for _,b,_ in r)
        a,b,s=play(n,lam,group(oth,lam)); tt+=a; mm+=b; per[n]=1000*a/b
        for k,v in s.items(): S[k]=S.get(k,0)+v
    return 1000*tt/mm,tt/S['steps'],S,per
THINK=[n for n in NM if n.endswith('t')]
CV={'today c8':(V8,B8,C8),'dspark v8 body+async commit':(V8,2.2,.35),'rows 2..6 on line 11.5..28':([0]+[11.55+3.3*i for i in range(6)],2.2,.35),'all x.7':([v*.7 for v in V8],2.2,.35),'6.7+1.7/row':([0]+[6.7+1.7*i for i in range(6)],2.2,.35)}
if __name__=='__main__':
    for g,G in (('PROSE',PROSE),('THINK',THINK),('CODE',CODE)):
        print(g)
        for nm,(V,B,C) in CV.items():
            r=run(G,V,B,C); print(' %-28s future %5.1f | rule %5.1f (%.2f/step, %s)'%(nm,rate(lambda a:orc(a,V,B,C),G),r[0],r[1],r[2]))
            o=[('tail',dict(tail=True))]+[('beside+%.1f'%p,dict(par=p)) for p in (0,.5,1.,1.9)]+[('drop %.1f'%d,dict(drop=d)) for d in (.4,.6,.8)]+[('drop.6+tail',dict(tail=True,drop=.6))]
            print('      '+'  '.join('%s %.1f'%(a,run(G,V,B,C,**k)[0]) for a,k in o))
