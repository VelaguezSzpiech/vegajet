"""Can a union of top base logits and top Markov biases replace the full Markov step? usage: short.py INDIR CAP. Rows from x.bin (CPU drafts); each row's previous token is the text's own, so only rows up to the first miss equal a live chain."""
import sys,runpy,numpy as np,torch
from pathlib import Path
I=Path(sys.argv[1]); f=sys.argv[2]; sys.argv=['score.py','dspark']; g=runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py',run_name='lib')
import torch.nn.functional as F, dspark_ref as ref
ck=ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214')); n,p,d=g['cap'](f); a=torch.from_numpy(np.fromfile(I/'anchor.bin','i4')).long()
me=ck.get('mtp.2.markov_head.embed.weight'); mh=ck.get('mtp.2.markov_head.head.weight'); pos=a[:,None]+torch.arange(5); e=me[d['ids'][pos].flatten().long()]
x=ref.rms(torch.from_numpy(np.fromfile(I/'x.bin','f4')).view(-1,5120),ck.get('mtp.2.norm.weight'),1e-20); true=d['ids'][pos+1]
N=len(x); b=torch.empty(N,129280); mk=torch.empty(N,129280)
for i in range(0,129280,8192): m=min(8192,129280-i); b[:,i:i+m]=F.linear(x,g['W'].read('output.weight',i,m)); mk[:,i:i+m]=e@mh[i:i+m].T
full=b+mk; base=full.argmax(1); o={'full':base}; proof={}
bt=b.topk(1024,1); mt=mk.topk(1024,1)
for kb,km in ((64,64),(256,64),(256,256),(256,1024),(1024,256),(1024,1024)):
    c=torch.cat([bt.indices[:,:kb],mt.indices[:,:km]],1); v,q=full.gather(1,c).max(1); o[(kb,km)]=c.gather(1,q[:,None])[:,0]
    proof[(kb,km)]=v>=bt.values[:,kb-1]+mt.values[:,km-1]  # no word outside both lists can win
live=(base.view(-1,5)==true).long().cumprod(1); live=torch.cat([torch.ones(len(a),1,dtype=torch.long),live[:,:-1]],1).flatten().bool()
for k,t in o.items():
    print('MEASURED',I.name,k,'tokens per step %.3f'%(1+(t.view(-1,5)==true).long().cumprod(1).sum(1).float().mean()),'same token %.4f, live rows %.4f'%((t==base).float().mean(),(t==base)[live].float().mean()))
    if k!='full': print('   proved exact on live rows %.3f'%proof[k][live].float().mean())
