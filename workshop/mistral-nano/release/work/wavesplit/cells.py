import numpy as np
rng=np.random.default_rng(42)
for m in (8,10,20,30):
 v=rng.normal(size=(3,m,3,1024)).astype('f2')
 words=np.empty((3,m,512,2,4),'u2')
 words[:,:,:,:,:3]=v.view('u2').reshape(3,m,3,512,2).transpose(0,1,3,4,2)
 for tag in [0,1,65535]:
  words[:,:,:,:,3]=tag
  a=words.reshape(3,m*4,128,2,4)
  assert (a[:,:,:,:,3]==tag).all()
  y=a[:,:,:,:,:3].view('f2').astype('f4').sum(axis=0).reshape(m,1024,3).transpose(0,2,1)
  assert (y.view('u4')==v.astype('f4').sum(axis=0).view('u4')).all()
 assert len(np.unique(v.view('u2')))>256
print('pair40 mapping and rank sums passed')
