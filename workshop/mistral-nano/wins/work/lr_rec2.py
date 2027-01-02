# Recall of the exact top-1 token in a rank-r first pass. Rows are read in order; memory stays bounded.
import numpy as np,sys
N,D=262144,3072; R=(256,512,1024,1536)
W=np.memmap('lr/W.f32',np.float32,'r',shape=(N,D)); V=np.fromfile('lr/V.f32',np.float32).reshape(D,D)
H=np.concatenate([np.load(p+'/final.npy').reshape(-1,D) for p in ('real40_v26','par40/ref')]).astype(np.float32)[:48]
HV=H@V; S=np.empty((len(H),N),np.float32); Q={r:np.empty((len(H),N),np.float32) for r in R}; V=V[:,:max(R)].copy()
for a in range(0,N,8192):
    w=np.array(W[a:a+8192]); S[:,a:a+8192]=H@w.T; p=w@V
    for r in R: Q[r][:,a:a+8192]=HV[:,:r]@p[:,:r].T
    if a%65536==0: print(a,flush=True)
top=S.argmax(1); i=np.arange(len(H)); print('rows',len(H),'top id >= 32768:',np.mean(top>=32768))
for r in R:
    rank=(Q[r]>Q[r][i,top][:,None]).sum(1); print(r,'recall@1/16/64/256/1024',[round(float(np.mean(rank<k)),2) for k in (1,16,64,256,1024)])
