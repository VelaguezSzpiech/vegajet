import numpy as np
rng=np.random.default_rng(99)
t=np.array([0x68,0x74,0x78,0x7a,0x7e,0x80,0x84,0x90],dtype='i')
m=np.array([0xd8,0xe4,0xe8,0xea,0xee,0xf0,0xf4,0],dtype='i')
for n in range(10):
 r=rng.integers(16,size=(20000,32));q=rng.integers(-128,128,r.shape)
 ref=((t[r&7]+(r&8))^128).astype('b')
 cand=(m[r&7]+(r&8)).astype('b')
 assert np.array_equal(ref,cand+16)
 assert np.array_equal((ref*q).sum(1)>>1,((cand*q).sum(1)>>1)+(q.sum(1)<<3))
print('PASS 200000 signed dot blocks, 6400000 code and activation pairs')
