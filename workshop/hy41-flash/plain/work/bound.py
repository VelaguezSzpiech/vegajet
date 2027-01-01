# how early can a strict bound reject rows of the output matrix? real weights, real final activations
import os; os.environ['OMP_NUM_THREADS']='4'; os.environ['OPENBLAS_NUM_THREADS']='4'
import sys,glob,time,numpy as np
sys.path.insert(0,'/srv/dev/projects/hy41-flash/ref'); 
import struct
F=glob.glob('/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of-00002.gguf')[0]
sys.path.insert(0,'/srv/dev-bulk/builds/hy41/ref/llama.cpp/gguf-py')
from gguf import GGUFReader
t=next(t for t in GGUFReader(F).tensors if t.name=='output.weight'); print(t.name,t.shape,t.tensor_type,flush=True)
raw=np.asarray(t.data).view(np.uint16).reshape(-1,3072); R0=raw.shape[0]
f32=lambda u:(u.astype(np.uint32)<<16).view(np.float32)
sel=(np.linspace(0,R0//64-1,210).astype(int)[:,None]*64+np.arange(64)).ravel(); W=np.concatenate([f32(raw[i:i+64]) for i in sel[::64]]); R=len(W)
X={k:np.load(f'/srv/dev-bulk/builds/hy41/draft2/dump/draft_{k}/head.npy') for k in('code','en','tool')}
P=[('real8',None)]
pos={k:np.linspace(5,len(v)-1,24).astype(int) for k,v in X.items()}
Q=np.concatenate([X[k][pos[k]] for k in X]).T.astype(np.float32)                  # test vectors
train=np.concatenate([np.delete(X[k],pos[k],0) for k in X]).astype(np.float32)
top=np.concatenate([np.partition(f32(raw[i:i+4096])@Q,-2,0)[-2:] for i in range(0,R0,4096)]); s=np.sort(top,0); T=s[-1]; print('best',np.percentile(T,[0,50,100]),'gap to second',np.percentile(T-s[-2],[0,25,50,75]),'norm x',np.linalg.norm(Q,axis=0)[[0,30,60]],'norm w',np.percentile(np.linalg.norm(W,axis=1),[0,1,50,99,100]),flush=True); del s
e=np.abs(W).max(1)/127; 
def study(name,W,Q,shift=0.0):
    KS=(192,384,768,1152,1536,1920,2304,2688)
    A=np.zeros((R,Q.shape[1]),np.float32); a=0; wr=(W.astype(np.float32)**2).sum(1,dtype=np.float64); xr=(Q**2).sum(0,dtype=np.float64); out=[]; rows=[]
    for k in KS:
        A+=W[:,a:k]@Q[a:k]; wr=wr-(W[:,a:k]**2).sum(1,dtype=np.float64); xr=xr-(Q[a:k]**2).sum(0,dtype=np.float64); a=k
        U=A+np.sqrt(np.maximum(wr,0))[:,None].astype(np.float32)*np.sqrt(np.maximum(xr,0)).astype(np.float32)
        alive=U>=(T-shift); tiles=alive[:R//64*64].reshape(R//64,64,-1).any(1)
        rows.append(alive.mean(0)); out.append(tiles.mean(0))
    print(name); print('  columns read      ',*('%6d'%k for k in KS)); print('  rows alive  median',*('%6.3f'%np.median(r) for r in rows)); print('  rows alive  worst ',*('%6.3f'%r.max() for r in rows)); print('  tiles alive median',*('%6.3f'%np.median(r) for r in out),flush=True)
study('natural order',W,Q)
o=np.argsort(-(np.sqrt((W**2).mean(0))*np.sqrt((train**2).mean(0)))); study('columns sorted by energy',W[:,o],Q[o])
m=W.mean(0); W-=m; Wc=W; Tsave=T; T=T-m@Q
o=np.argsort(-(np.sqrt((Wc**2).mean(0))*np.sqrt((train**2).mean(0)))); study('centred, sorted',Wc[:,o],Q[o])
C=(Wc.T@Wc)/R; ev,V=np.linalg.eigh(C); ev=ev[::-1]; V=V[:,::-1].astype(np.float32); print('energy of W in first 256/512/1024/1536/2048 directions',[round(float(ev[:k].sum()/ev.sum()),3) for k in(256,512,1024,1536,2048)],flush=True)
study('rotated to main directions of W',Wc@V,V.T@Q)
M=train.T@train/len(train)+np.eye(3072,dtype=np.float32)*float((train**2).mean())*0.01; ch=np.linalg.cholesky(M.astype(np.float64)); S=ch.T@C@ch; e2,U=np.linalg.eigh(S); 
ex,Vx=np.linalg.eigh(M.astype(np.float64)); Vx=Vx[:,::-1].astype(np.float32); print('energy of x in first 256/512/1024 own directions (test)',[round(float(np.mean(((Vx.T@Q)[:k]**2).sum(0)/(Q**2).sum(0))),3) for k in(256,512,1024)],flush=True)
study('rotated to main directions of x (fitted on other positions)',Wc@Vx,Vx.T@Q)
