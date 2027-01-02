# Rank-r scores are h V_r V_r^T w: project the few hidden rows, not the 262144 vocabulary rows.
import numpy as np
N,D=262144,3072; R=(256,512,1024,1536,2048)
W=np.memmap('lr/W.f32',np.float32,'r',shape=(N,D)); V=np.fromfile('lr/V.f32',np.float32).reshape(D,D)
H=np.concatenate([np.load(p+'/final.npy').reshape(-1,D) for p in ('real40_v30','par40/ref')]).astype(np.float32)[:40]
X=np.concatenate([H]+[(H@V[:,:r])@V[:,:r].T for r in R]); S=np.empty((len(X),N),np.float32)
for a in range(0,N,4096): S[:,a:a+4096]=X@np.asarray(W[a:a+4096]).T
n=len(H); top=S[:n].argmax(1); i=np.arange(n); print('rows',n,'distinct top ids',len(set(top)),'top id >= 32768:',np.mean(top>=32768))
for j,r in enumerate(R):
    Q=S[(j+1)*n:(j+2)*n]; rank=(Q>Q[i,top][:,None]).sum(1)
    print(r,'recall@1/16/64/256/1024',[round(float(np.mean(rank<k)),2) for k in (1,16,64,256,1024)],flush=True)
