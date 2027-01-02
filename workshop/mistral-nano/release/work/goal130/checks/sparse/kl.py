import os,numpy as np
from pathlib import Path
w=Path(__file__).resolve().parents[2];b=w.parent/'ten100.xSt4H2'
dtype=np.dtype([('header','<i4',2),('v','<f4',262144)])
def data(path):
 raw=np.memmap(path,mode='r',dtype=dtype)
 key=raw['header']; order=np.lexsort((key[:,1],key[:,0]))
 assert np.array_equal(key[order],np.array([(l,i) for l in range(10) for i in range(64)]))
 return raw['v'],order
truth=np.fromfile(b/'truth.i32','<i4')
base,bx=data(b/'stock.f32')
for m in [1,3]:
 path=w/f'sparse7/teacher{m}.f32'
 if not path.is_file() or path.stat().st_size!=dtype.itemsize*640:
  print('pending',m);continue
 cand,cx=data(path)
 total=hits=0;peak=0
 for i in range(0,640,8):
  x=base[bx[i:i+8]].astype(np.float64);y=cand[cx[i:i+8]].astype(np.float64)
  assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
  assert np.array_equal(np.argmax(x,axis=1),truth[i:i+8])
  hits+=int(np.sum(np.argmax(y,axis=1)==truth[i:i+8]))
  x-=np.amax(x,axis=1,keepdims=True);y-=np.amax(y,axis=1,keepdims=True)
  grid=np.exp(x);xz=grid.sum(axis=1);yz=np.exp(y).sum(axis=1)
  kl=(grid*(x-y)).sum(axis=1)/xz+np.log(yz/xz)
  assert np.all(kl>=-1.e-12);total+=kl.sum();peak=max(peak,kl.max())
 print(m,hits,total/640,peak,'quality', (hits>=634 and total/640<.005) if m==1 else (hits>=615 and total/640<=.015))
