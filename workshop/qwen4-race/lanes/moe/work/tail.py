import numpy as np
idx=np.fromfile('idx','u1').reshape(40,64,8); w=np.fromfile('weights','f4').reshape(idx.shape)
for M in [16,30,64]:
 print('rows',M,'threshold, routed tasks saved per 40 layers (cap4 cap8), picks/row kept, mean prob removed, p95 removed')
 for t in (0.,.005,.01,.02,.03,.04,.05,.06,.07,.08,.09,.10):
  keep=w[:,:M]>=t;keep[:,:,0]=True
  mass=(w[:,:M]*~keep).sum(2)
  counts=np.array([np.bincount(ids[mask],minlength=256) for l in range(40) for ids,mask in zip(np.array_split(idx[l,:M],1+(M>32)),np.array_split(keep[l],1+(M>32)))])
  tasks=np.array([((counts+k-1)//k).sum() for k in (4,8)])
  if not t: base=tasks;print('base',base)
  print('%5.3f %5d %5d %5.2f %6.3f %6.3f'%(t,*(base-tasks),keep.sum(2).mean(),mass.mean(),np.quantile(mass,.95)))
