import numpy as np
W=np.memmap('lr/W.f32',np.float32,'r',shape=(262144,3072)); V=np.fromfile('lr/V.f32',np.float32).reshape(3072,3072)
H=np.concatenate([np.load(p+'/final.npy') for p in ('real40_v26','v26x' if 0 else 'par40/ref')]).astype(np.float32); H=np.unique(H.round(6),axis=0); print(H.shape,H.dtype)
S=np.empty((len(H),262144),np.float32); HV=H@V; R=(128,256,512,768,1024,1536); Q={r:np.empty_like(S) for r in R}
for a in range(0,262144,8192):
    w=np.asarray(W[a:a+8192]); S[:,a:a+8192]=H@w.T; p=w@V[:,:1536]
    for r in R: Q[r][:,a:a+8192]=HV[:,:r]@p[:,:r].T
top=S.argmax(1); i=np.arange(len(H))
print('beyond 32768',np.mean(top>=32768))
for r in R:
    rank=(Q[r]>Q[r][i,top][:,None]).sum(1); print(r,'recall@1/16/64/256/1024',[round(float(np.mean(rank<k)),2) for k in (1,16,64,256,1024)],'MB/card',round(262144*r*1.06/3e6))
