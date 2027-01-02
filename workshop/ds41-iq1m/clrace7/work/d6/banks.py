import numpy as np,itertools,re
F='/srv/dev/projects/ds41-iq1m/clmega/work/dr1/d4.bin'   # 6 experts Down thirds, 5120 rows x 150 B
a=np.fromfile(F,'u1').reshape(-1,5120,3,50)
idx=a[...,2:34].astype(int); h=a[...,34:50].copy().view('<u2').astype(int)   # 8 half words, 4 lookups each
hi=np.stack([(h>>(3*k))&7 for k in range(4)],-1).reshape(*h.shape[:3],32); sg=np.repeat(h>>15,4,axis=-1)
ent=idx|hi<<8|sg<<11       # 12 bit entry number
e=ent.reshape(6,160,32,3,32).transpose(0,1,3,4,2)[:, ::4]   # expert, half wave, block, step, lane
e=e.reshape(-1,32); print(e.shape)
def cost(bankbits):
    b=sum(((e>>x)&1)<<i for i,x in enumerate(bankbits)); k=np.sort(b*4096+e,1); new=np.ones_like(k,bool); new[:,1:]=k[:,1:]!=k[:,:-1]
    c=np.stack([((k>>12==q)&new).sum(1) for q in range(8)],1); return c.max(1).mean(), new.sum(1).mean()
print('today bits 0,1,2',cost((0,1,2))); print('field 8,9,10',cost((8,9,10)))
r=sorted((cost(c)[0],c) for c in itertools.combinations(range(12),3)); print(r[:12]); print(r[-3:])
# best xor hash
p=np.random.default_rng(1).permutation(4096); b=p[e]&7
k=np.sort(b*4096+e,1); new=np.ones_like(k,bool); new[:,1:]=k[:,1:]!=k[:,:-1]; print('random bank',np.stack([((k>>12==q)&new).sum(1) for q in range(8)],1).max(1).mean())
