from pathlib import Path
import numpy as np
rng=np.random.default_rng(128)
x=rng.integers(0,256,(30,3456),dtype=np.uint8)
dst=np.full((96,1152),171,dtype=np.uint8)
dst[:,:960]=x[:,:3072].reshape(30,96,32).swapaxes(0,1).reshape(96,-1)
dst[:,1024:1144]=x[:,3072:].reshape(30,96,4).swapaxes(0,1).reshape(96,-1)
assert np.all(dst[:,960:1024]==171) and np.all(dst[:,1144:]==171)
for v in [5,11,17,21,23,34]:
 for tag in ['q','p']:
  g=Path(f'{tag}{v}.gate').read_text()
  assert 'FAIL' not in g and g.count('PASS')==2
 r=4+v//12
 for m in range(8,31):
  seen=[]
  for j in range(0,m,r):
   first=min(j,m-r)
   a=dst[:,first*32:(first+r)*32].reshape(96,r,32).swapaxes(0,1).reshape(r,3072)
   d=dst[:,1024+first*4:1024+(first+r)*4].reshape(96,r,4).swapaxes(0,1).reshape(r,-1)
   assert np.array_equal(np.concatenate([a,d],axis=1),x[first:first+r])
   seen+=list(range(j,first+r))
  assert seen==list(range(m))
print('PASS lossless Q8 stripe, R4/5/6 x M8..30, no overlap or out-of-range data, 24 strict gates')
