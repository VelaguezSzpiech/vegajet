"""Option (b) in small, CPU only, nothing stored: a correction in front of the draft's head (scale and shift of its 5,120 numbers, optional rank-8 part), fitted to our IQ1_S model's own word chances on 12 to 13 recorded texts and tested on the others (answers with and without thinking to one question stay together). Real draft state (original weights), real heads."""
import sys,struct,json; from pathlib import Path; import numpy as np, torch, torch.nn.functional as F
R='/srv/dev/projects/ds41-iq1m/'; sys.path[:0]=[R+'iq1s/src/tools','/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41']
from ram_t1_weights import Weights
import dspark_ref as ref
torch.set_num_threads(8); W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s',R+'iq1s/work/cpu/decode.so'); ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
z=np.load(R+'clprose/work/cache/all16.npz'); names=sorted({k.split('/')[0] for k in z.files}); X=[];Hh=[];Y=[];PV=[];own=[];sl=[]
with torch.no_grad():
    nw=ck.get('mtp.2.norm.weight').float()
    for i,n in enumerate(names):
        b=(Path(R)/f'iq1s/work/caps/{n}.cap').read_bytes(); N,p=struct.unpack('<2I',b[:8]); ids=torch.from_numpy(np.frombuffer(b,'i4',N,8).copy()).long(); h=torch.from_numpy(np.frombuffer(b,'f4',N*5120,8+8*N+4*N*1536).reshape(N,5120).copy()); a=torch.from_numpy(z[n+'/a']).long()
        x=torch.from_numpy(np.load(R+f'accept/work/cache/{n}_xraw.npy')).float().view(-1,5120); assert len(x)==5*len(a),(x.shape,len(a)); pos=(a[:,None]+torch.arange(5)).flatten()
        X.append(ref.rms(x,nw,1e-20)); Hh.append(h[pos]); Y.append(ids[pos+1]); PV.append(ids[pos]); own+=[i]*len(x); sl.append(torch.arange(5).repeat(len(a)))
    X=torch.cat(X);Hh=torch.cat(Hh);Y=torch.cat(Y);PV=torch.cat(PV);own=torch.tensor(own); me=ck.get('mtp.2.markov_head.embed.weight').float()[PV]; mh=ck.get('mtp.2.markov_head.head.weight').float()
    best=[]; tb=[]
    for i in range(0,129280,16160):
        w=W.read('output.weight',i,16160); v,k=(X@w.T+me@mh[i:i+16160].T).topk(32,-1); best.append((v,k+i)); v,k=(Hh@w.T).topk(32,-1); tb.append((v,k+i))
    pick=lambda q:torch.cat([a for _,a in q],1).gather(1,torch.cat([v for v,_ in q],1).topk(32,-1)[1]); full=pick(best); C=torch.unique(torch.cat([full.flatten(),pick(tb).flatten(),Y])); w=torch.cat([W.read('output.weight',int(c),1) for c in C]); mk=me@mh[C].T; y=torch.searchsorted(C,Y); T=(Hh@w.T).softmax(-1)
print('words in the small list',len(C),'| best word of the small list equals that of the full one: %.4f'%((X@w.T+mk).argmax(-1)==torch.searchsorted(C,full[:,0])).float().mean())
grp=torch.tensor([sorted({m[:-1] if m.endswith('t') else m for m in names}).index(m[:-1] if m.endswith('t') else m) for m in names])[own]; prose=torch.tensor([m.startswith('prose') for m in names])[own]
def right(l): return (l.argmax(-1)==y)
def valid(ok): o=ok.view(-1,5); return torch.cat([torch.ones(len(o),1,dtype=torch.bool),o[:,:-1].cumprod(1).bool()],1).flatten() # places whose words before are all right
def words(ok,m): return 1+ok.view(-1,5).long().cumprod(1).sum(1)[m.view(-1,5)[:,0]].float().mean().item()
base=X@w.T+mk; ok0=right(base); V=valid(ok0)
def fit(tr,rank,wd,steps=60):
    g=torch.zeros(5120,requires_grad=True); s=torch.zeros(5120,requires_grad=True); A=torch.randn(5120,max(rank,1))*.01; A.requires_grad_(); B=torch.zeros(max(rank,1),5120,requires_grad=True); P=[g,s]+([A,B] if rank else []); opt=torch.optim.AdamW(P,lr=2e-3,weight_decay=wd); idx=torch.nonzero(tr&V).flatten(); G=torch.Generator().manual_seed(1)
    f=lambda x:x*(1+g)+s*.1+((x@A)@B if rank else 0)
    for e in range(steps):
        b=idx[torch.randint(len(idx),(256,),generator=G)]; l=(f(X[b])@w.T+mk[b]).log_softmax(-1); loss=-(T[b]*l).sum(-1).mean()*.5+F.nll_loss(l,y[b])*.5; opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return f(X)@w.T+mk
folds=[[g for g in range(12) if g%4==k] for k in range(4)]
for rank,wd in ((0,.01),(0,1.),(8,.1)):
    ok=torch.zeros_like(ok0); tr_ok=[]
    for fo in folds:
        te=torch.isin(grp,torch.tensor(fo)); l=fit(~te,rank,wd); r=right(l); ok[te]=r[te]; tr_ok.append(words(r,~te))
    print(f'rank {rank} decay {wd}: prose, texts not fitted: word 1 right {ok0.view(-1,5)[prose.view(-1,5)[:,0],0].float().mean():.3f} -> {ok.view(-1,5)[prose.view(-1,5)[:,0],0].float().mean():.3f}, 1 + right words {words(ok0,prose):.3f} -> {words(ok,prose):.3f} | code {words(ok0,~prose):.3f} -> {words(ok,~prose):.3f} | on the fitted texts {words(ok0,prose|~prose):.3f} -> {np.mean(tr_ok):.3f}',flush=True)
