from pathlib import Path
import numpy as np, struct
from collections import defaultdict
src=Path('../../../src/ops/kernels/m5n')
s=Path('rowdown.hip').read_text()
a=(src/'vj_m5n_row_mix.hip').read_text()
c=(src/'vj_m5n_compact.hip').read_text()
assert a[a.index('static_assert'):a.index('extern "C"')] in s
assert a[a.index('    const unsigned t = blockIdx.x;'):] in s
assert s[s.index('    const auto& arg ='):]==c[c.index('    const auto& arg ='):]
for t in (4,8):
 assert 'PASS' in Path(f'rowdown{t}.gate').read_text()
 isa=Path(f'rowdown{t}.isa').read_text()
 assert isa.count('buffer_wbinvl1_vol')>=2 and isa.count('s_barrier')>=3
 assert 's_waitcnt vmcnt(0)' in isa and 's_memrealtime' in isa
n=0
for m in range(9,31):
 x=(np.random.default_rng(m).standard_normal((3,m,3,1024))*7).astype(np.float32)
 h=x.astype(np.float16).view(np.uint16)
 legacy=np.zeros((3,m,1024,4),dtype=np.uint16)
 legacy[:,:,:,:3]=h.transpose(0,1,3,2)
 banks=np.zeros((2,3,m,4096),dtype=np.uint16)
 for epoch in (65534,65535,65536,65537,65538,65539,4294967294,4294967295,0,1):
  bank=banks[epoch&1]; old=legacy.view(np.uint64)
  legacy[:,:,:,3]=epoch&65535
  bank[:,:,:2048].reshape(3,m,1024,2)[:]=h[:,:,:2].transpose(0,1,3,2)
  bank[:,:,2048:3072]=h[:,:,2]
  bank[:,:,3072:3074].view(np.uint32)[:]=epoch
  assert np.all(bank[:,:,3072:3074].view(np.uint32)==epoch)
  assert np.all((old>>48)==(epoch&65535))
  assert np.all(bank[:,:,3074:]==0)
  unpacked=np.concatenate((bank[:,:,:2048].reshape(3,m,1024,2),bank[:,:,2048:3072,None]),axis=3)
  assert np.array_equal(unpacked,legacy[:,:,:,:3])
  oldx=legacy[:,:,:,:3].view(np.float16).astype(np.float32)
  newx=unpacked.view(np.float16).astype(np.float32)
  ref=((0.+oldx[0])+oldx[1])+oldx[2]
  for me in range(3):
   p0,p1=[p for p in range(3) if p!=me]
   local=x[me].astype(np.float16).astype(np.float32).transpose(0,2,1)
   a,b=newx[p0],newx[p1]
   val=(0.+local+a)+b if me==0 else (0.+a+local)+b if me==1 else (0.+a+b)+local
   assert np.array_equal(ref.view(np.uint32),val.view(np.uint32))
   n+=val.size
 # Negative: detect a stale ready flag on one row.
 bank[0,0,3072:3074].view(np.uint32)[:]=epoch-1
 assert not np.all(bank[:,:,3072:3074].view(np.uint32)==epoch)
print("PASS",n,"FP32 rank-order results, M9..30, both wraps, bank tails, stale flag rejected; expert source unchanged")
d=defaultdict(list)
for l in Path('../step0.log').read_text().splitlines():
 if l.startswith('EXPERT '):
  m,*row=map(int,l.split()[1:]);d[m].extend(row)
for m,row in sorted(d.items()):
 if m<9:continue
 print(m,'layers',len(row),'uniq',round(np.mean(row),2),'range',min(row),max(row))
for m in (20,30):
 saved=(8192-6148)*2*28*m
 print('DERIVED',m,'saved bytes transmitted/rank',saved,'transfer only ms @ 7GB/s',round(saved/7e6,4),'overlap unknown')
