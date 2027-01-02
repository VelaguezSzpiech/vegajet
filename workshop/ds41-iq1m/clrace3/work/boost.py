"""Context words added to the draft scores (c): score = base + Markov + b1*[token in text so far] + b2*log(1+count) + b3*[bigram (prev,token) seen] + b4*log(1+recent)
b chosen on the other texts only (coordinate search on expected tokens of a five-chain); judged on the left-out text."""
import numpy as np
from ceil import T,PROSE,CODE
D=np.load('cache/top256.npz'); me=D['me'].astype(np.float32); mh=D['mh'].astype(np.float32)
NM=list(T); THINK=[n for n in NM if n.endswith('t')]
S={}
for n in NM:
    t=T[n]; ids=t['ids'].astype(int); I=D[n+'/i'].astype(int); V=D[n+'/v']; ci=D[n+'/ci']; cv=D[n+'/cv']
    # candidate list per slot = best 64 + every token of the text so far; features do not depend on later tokens
    rows=[]
    for q,a in enumerate(t['a']):
        past=ids[:a+1]; u,c=np.unique(past,return_counts=True); cnt=dict(zip(u,c)); last={x:i for i,x in enumerate(past)}; big={}
        for x,y in zip(past[:-1],past[1:]): big.setdefault(x,{}); big[x][y]=big[x].get(y,0)+1
        r=[]; a_id=ids[a]
        for j in range(5):
            top=I[q,j,:64]; pos=np.searchsorted(ci,u); pv=int(a_id) if j==0 else int(t['lin_id'][q,j-1,0]); L=t['lin_id'][q,j].astype(int); ids_=np.r_[top,u,L]; v=np.r_[V[q,j,:64],cv[q,j][pos],t['lin_val'][q,j]-mh[L]@me[pv]]
            ids_,k=np.unique(ids_,return_index=True); v=v[k]
            f=np.array([[1. if x in cnt else 0.,np.log1p(cnt.get(x,0)),np.exp(-(a-last[x])/50) if x in last else 0.] for x in ids_])
            r.append((ids_,v,f))
        rows.append((r,big))
    S[n]=rows
def accepted(n,b):
    t=T[n]; ids=t['ids'].astype(int); out=[]
    for q,a in enumerate(t['a']):
        r,big=S[n][q]; prev=ids[a]; g=0
        for j in range(5):
            i,v,f=r[j]; s=v+b[4]*(mh[i]@me[prev])+f@b[:3]
            if b[3] and prev in big:
                m=big[prev]; s=s+b[3]*np.array([1. if x in m else 0. for x in i])
            x=i[s.argmax()]
            if x!=ids[a+1+j]: break
            g+=1; prev=x
        out.append(g)
    return np.array(out)
def tokens(ac,k=5):
    i=s=0
    while i<len(ac): i+=1+min(k,ac[i]); s+=1
    return i,s
if __name__=='__main__':
    z=np.array([0,0,0,0,1.]); base={n:accepted(n,z) for n in NM}
    chk={n:np.cumprod(T[n]['lin_id'][:,:,0]==T[n]['ids'][T[n]['a'][:,None]+np.arange(1,6)],1).sum(1) for n in NM}
    print('replay equals recorded chain:',{n:int((base[n]!=chk[n]).sum()) for n in NM},flush=True)
    grid=[(0,(.25,.5,1.)),(1,(.1,.25,.5)),(2,(.25,.5,1.)),(3,(.25,.5,1.,2.)),(4,(.8,.9,1.1,1.2)),(0,(-.5,-.25)),(1,(-.25,-.1))]
    cache={}
    def ac(n,b):
        k=(n,tuple(b))
        if k not in cache: cache[k]=accepted(n,np.array(b))
        return cache[k]
    for gn,G in (('PROSE',PROSE),('THINK',THINK),('CODE',CODE)):
        A=[];B=[]
        for n in G:
            oth=[m for m in G if m!=n]; val=lambda b:sum(ac(m,b).sum() for m in oth); b=[0,0,0,0,1.]; best=val(b)
            for c,vs in grid:
                for v in vs:
                    q=list(b); q[c]=v; w=val(q)
                    if w>best: best,b=w,q
            x=ac(n,b); A.append((base[n].mean(),(base[n]>0).mean())); B.append((x.mean(),(x>0).mean())); print(' ',gn,n,'chosen elsewhere',b,'accepted per anchor %.3f -> %.3f, first word %.3f -> %.3f'%(base[n].mean(),x.mean(),(base[n]>0).mean(),(x>0).mean()),flush=True)
        print(gn,'mean accepted, first word: before',np.mean(A,0).round(3),'after, held out',np.mean(B,0).round(3))
