# Experts of blk.40 as one fp16 file, so that they can be memory-mapped (page cache, not process memory).
from head import *
H=Head(); H.m.c.cache_gb=0; p='/srv/ai/work/m5n-scratch/mtp_experts.f16'; bad=0
w=np.memmap(p,np.float16,'w+',shape=(512,2,4096*768))
for e in range(512):
    for i,k in enumerate(('w1','w2')):
        a=np.asarray(H.m.expert(pre,e,k),F); b=a.astype(np.float16); bad+=int((b.astype(F)!=a).sum()); w[e,i]=b.ravel()
    if e%64==0: print(e,a.shape,'inexact',bad,flush=True)
w.flush(); print('done inexact',bad)
