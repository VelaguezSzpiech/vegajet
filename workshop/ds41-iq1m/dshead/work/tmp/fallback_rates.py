import sys, runpy, numpy as np, torch
from pathlib import Path
INS=sys.argv[1:]
sys.argv=['score.py','dspark']
g=runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py',run_name='lib')
import torch.nn.functional as F, dspark_ref as ref
torch.set_num_threads(2)
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214/'))
me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight')
nw=ck.get('mtp.2.norm.weight')
starts=[0,43094,86187]; counts=[43094,43093,43093]
for I in [Path(x) for x in INS if Path(x).exists()]:
    a=torch.from_numpy(np.fromfile(I/'anchor.bin','i4')).long()
    ids=torch.from_numpy(np.fromfile(I/'ids.bin','i4')).long()
    x=torch.from_numpy(np.fromfile(I/'x.bin','f4')).reshape(-1,5120)
    x=ref.rms(x,nw,1e-20)
    A=len(a); N=len(x)
    pos=a[:,None]+torch.arange(5)
    prev=ids[pos].reshape(-1)
    N=len(x)
    b=torch.empty(N,129280); mk=torch.empty(N,129280)
    for i in range(0,129280,8192):
        m=min(8192,129280-i)
        b[:,i:i+m]=F.linear(x, g['W'].read('output.weight',i,m))
    e=me[prev]
    for i in range(0,129280,8192):
        m=min(8192,129280-i)
        mk[:,i:i+m]=e@mh[i:i+m].T
    # local top256 per card
    bts=[]; mts=[]; bvs=[]; mvs=[]
    for s,c in zip(starts,counts):
        v,idx=b[:,s:s+c].topk(256,dim=1); bts.append(idx+s); bvs.append(v)
        v,idx=mk[:,s:s+c].topk(256,dim=1); mts.append(idx+s); mvs.append(v)
    cand=torch.cat(bts+mts,1)
    full=b+mk
    bestv=full.gather(1,cand).max(1).values
    T=torch.stack([bvs[r][:,-1]+mvs[r][:,-1] for r in range(3)],1).max(1).values
    passed=bestv>T
    fb=(~passed).view(A,5)
    # live rows: full Markov picks match next token; row m live if rows < m correct
    basepick=full.argmax(1)
    true=ids[pos+1]
    ok=(basepick.view(A,5)==true).long().cumprod(1)
    live=torch.cat([torch.ones(A,1,dtype=torch.long),ok[:,:-1]],1).bool()
    fb_live=(fb & live)
    print('RESULT',I.name,'anchors',A,'rows',N,'fallback all',int(fb.sum()),'/',int(fb.numel()),'=%.2f%%'%(100*fb.float().mean()),
          'live rows',int(live.sum()),'live fb',int(fb_live.sum()),'=%.2f%%'%(100*fb_live.sum()/max(1,live.sum())))
    print('  per position all:', ' '.join('%d:%d/%d'%(j,int(fb[:,j].sum()),A) for j in range(5)))
    print('  per position live:', ' '.join('%d:%d/%d'%(j,int(fb_live[:,j].sum()),int(live[:,j].sum())) for j in range(5)))
