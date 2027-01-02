import numpy as np, sys, os
O='/srv/dev-bulk/builds/hy41/prod/study3/'; V=120832
def load(m): return np.memmap(O+m+'.f32',np.float32,'r').reshape(-1,V)
def ls(x): x=x.astype(np.float64); x=x-x.max(-1,keepdims=True); return x-np.log(np.exp(x).sum(-1,keepdims=True))
b=load('base')
for m in sys.argv[1:]:
    q=load(m); n=min(len(b),len(q)); k=[]; t=0
    for i in range(n):
        p,r=ls(b[i]),ls(q[i]); k.append((np.exp(p)*(p-r)).sum()); t+=b[i].argmax()==q[i].argmax()
    k=np.array(k); print(f'{m:6s} positions {n}: KLD mean {k.mean():.5f} median {np.median(k):.5f} p95 {np.quantile(k,.95):.5f} worst {k.max():.4f} | best word equal {t}/{n} = {100*t/n:.2f} %')
