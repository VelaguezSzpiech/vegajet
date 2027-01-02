# Approximate count only: GEMV order is not the GPU order. No claim about accuracy.
import numpy as np
import sys
from pathlib import Path
D=Path(sys.argv[1]); x=np.fromfile(D/'x.bin',dtype='<f4').reshape(-1,3072)
z=np.linalg.norm(x,axis=1)*1.0005
h=[];l=[]
with open(D/'q.bin','rb') as f:
    for i in range(630):
        q=np.fromfile(f,dtype='i1',count=64*3072).reshape(192,64,16).transpose(1,0,2).reshape(64,-1)
        s,e=np.fromfile(f,dtype='<f4',count=128).reshape(2,64,1)
        a=(q.astype('f')@x.T)*s; h.append(a+e*z); l.append((a-e*z).max(0))
h=np.array(h); l=np.array(l)
t=np.full((64,len(z)),-np.inf)
for i in range(len(l)): t[i%64]=np.maximum(t[i%64],l[i])
for k in (1,8,32,64):
    m=(h>=np.sort(t,axis=0)[-k]); print('ESTIMATE',k,m.sum((0,1)), 'worst tile',m.sum(1).max(0),'ideal threshold',(h>=np.sort(l,axis=0)[-k]).sum((0,1)))
