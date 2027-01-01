import sys,numpy as np
sys.path.insert(0,'.'); src=open('/srv/dev/projects/hy41-flash/core/src/tools/hy41_accuracy_report.py').read().split("def rel(")[0]
sys.argv=['x','/srv/dev-bulk/builds/hy41/core/dump-acc']; exec(src)
print('case arm | relL2 median max | max logit diff | best changed | margins plain at changes | KL max || order')
def st(X,Xb,P,Pb):
    r=[];m=[];ch=[];kl=[]
    for p in sorted(P):
        a,b=X[p],P[p]; r.append(np.linalg.norm(a-b)/np.linalg.norm(b)); m.append(abs(a-b).max())
        la=a-a.max(); la-=np.log(np.exp(la).sum()); lb=b-b.max(); lb-=np.log(np.exp(lb).sum()); kl.append(float((np.exp(lb)*(lb-la)).sum()))
        if Xb[p]!=Pb[p]: s=np.sort(b); ch.append((p,round(s[-1]-s[-2],4)))
    return np.array(r),np.array(m),ch,np.array(kl)
for s in('o200','v200','o1m','v1m'):
    P,Pb=read(f'{D}/plain/{s}.hyg'); print(s,'positions',len(P),'finite',all(np.isfinite(v).all() for v in P.values()),'logit norm',round(float(np.linalg.norm(P[min(P)])),1),'std',round(float(P[min(P)].std()),3))
    for n,f in(('nudge',f'{D}/plain/{s}n.hyg'),('e0',f'{D}/multi/e0/{s}.hyg'),('e1',f'{D}/multi/e1/{s}.hyg')):
        X,Xb=read(f); r,m,c,k=st(X,Xb,P,Pb); print(f'  {n:6} relL2 med {np.median(r):.2e} max {r.max():.2e} first {r[0]:.2e} | logit diff med {np.median(m):.4f} max {m.max():.4f} | best changed {len(c)} {c} | KL max {k.max():.2e}')
    a,ab=read(f'{D}/multi/e0/{s}.hyg'); b,bb=read(f'{D}/multi/e1/{s}.hyg'); r,m,c,k=st(b,bb,a,ab); print(f'  e1-e0  relL2 med {np.median(r):.2e} max {r.max():.2e} | max {m.max():.4f} | best changed {len(c)}')
