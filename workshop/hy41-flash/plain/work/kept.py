import os; os.environ['OPENBLAS_NUM_THREADS']='4'
import sys,glob,numpy as np
sys.path.insert(0,'/srv/dev-bulk/builds/hy41/ref/llama.cpp/gguf-py'); from gguf import GGUFReader
t=next(t for t in GGUFReader(glob.glob('/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of-00002.gguf')[0]).tensors if t.name=='output.weight')
raw=np.asarray(t.data).view(np.uint16).reshape(-1,3072)
names=('code','en','tool'); X=[np.load(f'/srv/dev-bulk/builds/hy41/draft2/dump/draft_{k}/head.npy') for k in names]; X=[x[np.linspace(5,len(x)-1,40).astype(int)] for x in X]; Q=np.concatenate(X).T.astype('f4'); nx=np.linalg.norm(Q,axis=0)*1.0005
for c,(b,e) in enumerate(((0,40320),(40320,80576),(80576,120832))):
    hi=[];lo=[]
    for i in range(b,e,2048):
        w=(raw[i:min(i+2048,e)].astype('u4')<<16).view('f4'); s=np.abs(w).max(1)/127; q=np.rint(w/s[:,None]).astype('f4'); A=(q@Q)*s[:,None]
        sq=q*s[:,None]; E=np.linalg.norm(w-sq,axis=1)+4*3072*2.**-24*(np.linalg.norm(w,axis=1)+np.linalg.norm(sq,axis=1)); d=E[:,None]*nx; hi.append(A+d); lo.append((A-d).max(0))
    hi=np.concatenate(hi); T=np.max(lo,0); k=(hi>=T); n=k.sum(0); g=np.zeros((630,n.size),int); np.add.at(g,np.arange(len(k))//64%630,k); print('card',c,'rows kept: median %d, mean %.0f, 90%% %d, max %d of %d; most rows in one pick group, median %d, 90%% %d; bound E|x| median %.3f'%(np.median(n),n.mean(),np.percentile(n,90),n.max(),e-b,np.median(g.max(0)),np.percentile(g.max(0),90),np.median(d)),flush=True)
