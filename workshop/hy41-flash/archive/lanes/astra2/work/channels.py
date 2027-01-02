# Approximate 4K channel concentration over all real output allocations.
from pathlib import Path
import struct,numpy as np
x=[]
for s in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines():
 p=s.split()
 if p[0]=='LAUNCH' and p[1]=='0' and p[3]=='vj_hy41_q8s_one_l16' and p[4]=='out':x.append(struct.unpack_from('<Q',bytes.fromhex(p[8]))[0])
assert len(x)==30
# all 64-byte lines of a record: 16 groups of 4 and 4 lines of scales
base=np.array(x)[:,None,None,None];t=np.arange(48)[None,:,None,None];w=np.arange(16)[None,None,:,None]
line=np.arange(68)[None,None,None,:];result=[]
for op in ('rot','xor'):
 for seed in range(16):
  # Physical waves arrive four per unit. Account for 6 or 5 records per wave.
  j=(w+t*seed if op=='rot' else w^(t*seed))&15
  rec=t*88+j*5+np.minimum(j,8)
  score=[]
  for step in (0,1,2,3,4,5):
   k=((base>>6)+(rec+step)*68+line)>>6;ch=(k^(k>>5)^(k>>10)^(k>>15))&31
   ch=ch.reshape(30,48,4,4,68).transpose(0,2,1,3,4).reshape(120,-1)
   if step==5:ch=np.where(np.broadcast_to(j<8,(30,48,16,68)).reshape(30,48,4,4,68).transpose(0,2,1,3,4).reshape(ch.shape),ch,32)
   load=np.bincount((ch+np.arange(120)[:,None]*33).ravel(),minlength=3960).reshape(120,33)[:,:32];score.append(load.max(1).mean())
  result.append((round(sum(score),1),op,seed))
print('mean peak channel lines by cohort',sorted(result))
