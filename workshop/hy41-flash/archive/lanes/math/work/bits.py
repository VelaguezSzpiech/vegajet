# CPU screen sensitivity on actual outputs. No change of the final arithmetic.
from pathlib import Path
import sys,numpy as np
D=Path(sys.argv[1]); x=np.fromfile(D/'x.bin',dtype='<f4').reshape(-1,3072).T
W=np.memmap(D/'w.bin',dtype='<u2',mode='r').reshape(-1,3072)
z=np.linalg.norm(x,axis=0)*1.0005
for bits in (8,7,6):
    m=2**(bits-1)-1; h=[];l=[];a=[];y=[]
    for i in range(0,len(W),256):
        w=(W[i:i+256].astype(np.uint32)<<16).view('f');n=np.linalg.norm(w,axis=1,keepdims=True)
        peak=np.abs(w).max(1,keepdims=True); best=np.full_like(n,np.inf);bq=np.zeros_like(w)
        for frac in [1,.99,.97,.94,.9,.85,.8,.75,.7,.65]:
            s=np.maximum(peak*(frac/m),1e-10); q=np.clip(np.rint(w/s),-m,m)*s
            e=np.linalg.norm(q-w,axis=1,keepdims=True)
            bq=np.where(e<best,q,bq); best=np.minimum(best,e)
        # Worst path 768 FMAs for screen and 32 rounding steps in h1. Conservative 2^-13 on each norm.
        e=(best+2**-13*(n+np.linalg.norm(bq,axis=1,keepdims=True)))*1.0001
        v=bq@x; h.append(v+e*z);l.append(v-e*z);a.append(v);y.append(w@x)
    H,L,A,Y=map(np.vstack,(h,l,a,y)); T=L.max(0); t=Y[A.argmax(0),np.arange(x.shape[1])]
    print(bits,'ESTIMATE survivors', (H>=T).sum(0),'max/tile',(H>=T).reshape(-1,64,3).sum(1).max(0), 'exact seed',(H>=t).sum(0),'max/tile',(H>=t).reshape(-1,64,3).sum(1).max(0),'errors',((H<Y)|(L>Y)).sum(),flush=True)
