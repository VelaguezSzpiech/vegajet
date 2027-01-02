from pathlib import Path
import numpy as np
rng=np.random.default_rng(42)
def signed(a):
 return ((a.astype(np.int32)&15)^8)-8
for n in (128,1376,3072,4096,87392):
 for m in (20,30):
  assert (n//32*3072)*4==n*3072//8
  assert (m-1)*3456+3072+95*4+4==m*3456
  assert (n-1)//32*3072+95*32+(n-1)%32==n*96-1
for q in range(32):
 a=rng.integers(-128,128,(4096,32),dtype=np.int32)
 w=rng.integers(-7,8,a.shape,dtype=np.int32)
 x,y=np.split(a,2,axis=1)
 l=((x&15)|((y&15)<<4))^136
 h=((x>>4)&15)|(y&240)
 lo=np.concatenate((signed(l),signed(l>>4)),axis=1)
 hi=np.concatenate((signed(h),signed(h>>4)),axis=1)
 meta=((w.sum(1)*8).astype(np.uint32)<<16)|np.uint32(0x7bff)
 bias=meta.view(np.int32)>>16
 assert np.array_equal((a*w).sum(1),16*(hi*w).sum(1)+(lo*w).sum(1)+bias)
 assert not np.array_equal((a*w).sum(1),(lo*w).sum(1)+bias)
for code in (5,11,17,21,23):
 gate=Path('p%d.gate'%code).read_text()
 assert 'FAIL' not in gate and gate.count('PASS')==2
print('PASS W4 exact A8 recovery, 131072 blocks, poisoned high half rejected, bounds, 5 gates')
