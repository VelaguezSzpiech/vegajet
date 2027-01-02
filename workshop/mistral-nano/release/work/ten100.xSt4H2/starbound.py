import numpy as np
for K in [1632,4096]:
 with open(f'../wavesplit/group_3072x{K}.bin','rb') as f:
  h=np.fromfile(f,'<u4',11)
  assert list(h[:7])==[30,2,1,0,0,3072,K]
  nb=K//32
  x=np.fromfile(f,'i1',30*K).reshape(30,nb,32)
  xs=np.fromfile(f,'<f4',30*nb).reshape(30,nb)
  w=np.fromfile(f,'i1',3072*K).reshape(3072,nb,32)
  d=np.fromfile(f,'<f2',3072*nb).reshape(3072,nb).astype('f')
  assert not f.read(1)
 y=np.zeros((30,3072),dtype='f')
 for k in range(nb):
  p=x[:,k].astype('i')@w[:,k].astype('i').T
  y+=p.astype('f')*(xs[:,k,None]*d[None,:,k])
 p=y.astype('e').astype('f')
 # Like xpair.cpp, synthesize peer inputs by shifting real rows by one.
 total=p+np.roll(p,-1,0)+np.roll(p,-2,0)
 gap=np.abs(total-total.astype('e').astype('f'))
 print(K,'max extra rounding',gap.max(),'count >=1e-4',np.count_nonzero(gap>=1e-4),'of',gap.size,'RMS',np.mean(gap**2)**.5)
