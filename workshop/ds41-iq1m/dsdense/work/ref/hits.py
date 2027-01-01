"""Tokens per step from saved draft rows. usage: hits.py INDIR FILE.cap"""
import sys,runpy,numpy as np,torch
from pathlib import Path
I=Path(sys.argv[1]); f=sys.argv[2]; sys.argv=['score.py','dspark']; g=runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py',run_name='lib')
import torch.nn.functional as F, dspark_ref as ref
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')); n,p,d=g['cap'](f); a=torch.from_numpy(np.fromfile(I/'anchor.bin','i4')).long()
nw=ck.get('mtp.2.norm.weight'); me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight'); pos=a[:,None]+torch.arange(5); e=me[d['ids'][pos].flatten().long()]
X={k:torch.from_numpy(np.fromfile(I/(k+'.bin'),'f4')).view(-1,5120) for k in ('x','x_noise','card_x') if (I/(k+'.bin')).exists()}; T={}
for k,x in X.items():
    t=g['head'](ref.rms(x,nw,1e-20),lambda i,m:e@mh[i:i+m].T).view(-1,5); T[k]=t; ok=(t==d['ids'][pos+1]).long().cumprod(1); r=((x-X['x']).norm(dim=1)/X['x'].norm(dim=1)).quantile(torch.tensor([.5,.9,1.])).tolist()
    print('MEASURED',I.name,k,'tokens per step %.2f'%(1+ok.sum(1).float().mean()),'same draft token as CPU %.3f'%(t==T['x']).float().mean(),'relL2 median/90%%/max %.3f %.3f %.3f'%tuple(r))
