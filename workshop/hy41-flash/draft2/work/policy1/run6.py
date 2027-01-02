from data import *
from sim import *
import numpy as np, re
R='/srv/dev/projects/hy41-flash'
L=open(f'{R}/draft2/work/cards/few1.log').read()
out=[int(x) for x in re.search(r'^case copyedit: 460 tokens in, out: ([\d ]+)',L,re.M)[1].split()]
F=[int(x) for x in np.fromfile(f'{R}/ffn/work/copy/copyedit.i32',np.int32)]; nin=len(F); F=F+out
Fc,_,Dd=npz('code'); pool=[c for d,c in Dd.values()]
poolr=[]
for a,(d,c) in Dd.items():
    acc=0
    while acc<3 and a+1+acc<len(Fc) and d[acc]==Fc[a+1+acc]: acc+=1
    poolr.append((c,acc))
def run(maxk,copy=5,seed=0,C8=1270):
    rng=np.random.default_rng(seed); CC=C+[C[3]+C8*i for i in range(1,maxk-3)]
    pos=nin; end=nin+len(out)-1; us=0; tok=0; r=0; nc=0
    while pos<end:
        k=min(maxk,end-pos); cp=copyd(F[:pos+1],k-1,copy) if k>1 else None
        if cp: d=cp; nc+=1
        else:
            c,acc=poolr[rng.integers(len(poolr))]; k=min(k,4,rows_for(.8)(c))
            us+=D; d=[F[pos+1+i] if i<acc else -1 for i in range(k-1)]
        us+=H+CC[k-1]; a=0
        while a<k-1 and F[pos+1+a]==d[a]: a+=1
        pos+=1+a; tok+=1+a; r+=1
    return 1e6*tok/us, r, nc
for mk in (4,6,8):
    res=[run(mk,seed=s) for s in range(30)]
    print('copyedit rows<=%d: %.0f tok/s, rounds %.0f, copy rounds %.0f'%(mk,*np.mean(res,0)))
