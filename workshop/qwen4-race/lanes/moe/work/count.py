import csv, numpy as np
from collections import Counter
f='/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv'
L=[r for r in csv.DictReader(open(f)) if r['context']=='118K' and r['chats']=='30' and r['drafts']=='0' and r['card']=='1' and r['part'].startswith('experts')]
idx=np.fromfile('idx','u1').reshape(-1,64,8); w=np.fromfile('weights','f4').reshape(idx.shape)
N=len(idx)
for M in [16,30,64]:
 R=[];H=[];rep=Counter();saves=[]
 for l in range(N):
  names=' '.join(r['kernel'] for r in L if int(r['layer'])==l)
  b=192*2048//32
  up=b*2*(20 if 'up_q4k' in names else 24);dn=b*(28 if 'q6k' in names else 24);sh=b*34*3
  p=idx[l,:M]; a=np.bincount(p.ravel(),minlength=256); U=(a>0).sum();H.append(np.bincount(a,minlength=65));chunks=np.array_split(p,1+(M>32)); reads=sum((np.bincount(q.ravel(),minlength=256)+3)//4 for q in chunks);rep.update(reads[a>0].tolist())
  def tasks(t,k=4):
   ok=w[l,:M]>=t;ok[:,0]=True
   return sum(((np.bincount(q[h])+k-1)//k).sum() for q,h in zip(np.array_split(p,1+(M>32)),np.array_split(ok,1+(M>32))))
  A=tasks(0); B=tasks(0,8); now=A*(up+dn)+sh*((M+3)//4); once=U*(up+dn)+sh; eight=B*(up+dn)+sh*((M+7)//8)
  R.append([U,A,B,now/1e6,once/1e6,eight/1e6,now/842000,once/842000,eight/842000]);saves.append([A-tasks(t) for t in [.005,.01,.02,.03,.04,.05,.06,.08,.1]])
 np.savetxt(f'layers{M}.tsv',R,delimiter='\t',fmt='%.3f',header='U T4 T8 MB4 MB1 MB8 us4 us1 us8 (layer 0..39)')
 R=np.array(R);print('M',M,'N',N,'unique min/max',R[:,0].min(),R[:,0].max(),'reads',rep,'avg',R[:,1].sum()/R[:,0].sum());print('mean U T4 T8, MB/layer 4 once 8; us/40');print(np.round(R.mean(0),2),np.round(R.mean(0)[-3:]*40,1)); print('hist',np.mean(H,0)[:12]);print('tail saves',np.sum(saves,0));print('representative layers',np.argsort(np.linalg.norm((R[:,:3]-R[:,:3].mean(0)),axis=1))[:5]);print('U',R[:,0].astype(int))
