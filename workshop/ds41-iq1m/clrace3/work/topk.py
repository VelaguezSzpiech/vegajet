"""Slot scores of the draft before the Markov term: keep the best 256 tokens per slot (union with truth and context tokens is made in boost.py)."""
import sys,struct,numpy as np,torch,time
from pathlib import Path
R=Path('/srv/dev/projects/ds41-iq1m'); O=Path('/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
sys.path[:0]=[str(R/'iq1s/src/tools'),str(O)]
from ram_t1_weights import Weights
import dspark_ref as ref
torch.set_num_threads(6); torch.set_grad_enabled(False)
W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',str(R/'iq1s/work/cpu/decode.so')); ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
z=np.load(R/'clprose/work/cache/all16.npz'); names=sorted({k.split('/')[0] for k in z.files})
nw=ck.get('mtp.2.norm.weight').float(); me=ck.get('mtp.2.markov_head.embed.weight').float(); mh=ck.get('mtp.2.markov_head.head.weight').float()
xs=[torch.from_numpy(np.load(R/f'accept/work/cache/{n}_xraw.npy')) for n in names]; ln=[len(x) for x in xs]
xn=ref.rms(torch.cat(xs).view(-1,5120),nw,1e-20); N=len(xn); del xs; K=64
tv=torch.full((N,K),-1e9); ti=torch.zeros((N,K),dtype=torch.long); lse=torch.full((N,),-1e9)
ctx=[torch.unique(torch.from_numpy(z[n+'/ids'].astype(np.int64))) for n in names]; ctxs=[torch.zeros(l*5,len(c)) for l,c in zip(ln,ctx)]
t0=time.time()
for i in range(0,129280,2048):
    m=min(2048,129280-i); s=<email>('output.weight',i,m).T
    sv,sj=s.topk(K,1); v,j=torch.cat([tv,sv],1).topk(K,1); ti=torch.cat([ti,sj+i],1).gather(1,j); tv=v; o=0
    for q,(l,c) in enumerate(zip(ln,ctx)):
        w=(c>=i)&(c<i+m); ctxs[q][:,w]=s[o:o+l*5][:,c[w]-i]; o+=l*5
    print(i,round(time.time()-t0),flush=True)
o=0; d=dict(me=me.half().numpy(),mh=mh.half().numpy())
for q,(n,l) in enumerate(zip(names,ln)):
    d[n+'/v']=tv[o:o+l*5].view(l,5,K).numpy(); d[n+'/i']=ti[o:o+l*5].view(l,5,K).int().numpy(); d[n+'/cv']=ctxs[q].view(l,5,-1).numpy(); d[n+'/ci']=ctx[q].numpy(); o+=l*5
np.savez('cache/top256.npz',**d); print('ok',time.time()-t0)
