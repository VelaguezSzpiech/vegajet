"""Conservative memory-only screen using measured stacked rank stages."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,re,sys
here=Path(__file__).resolve().parent
s=(here/'orig.isa').read_text().split('<vj_m5n_block_remap>')[0]
counts=Counter(line.split()[0] for line in s.splitlines() if '//' in line)
print('baseline static VALU',sum(v for k,v in counts.items() if k.startswith('v_')),'dot4',counts['v_dot4_i32_i8'],'128-bit LDS loads',counts['ds_read_b128'])
# Every possible packed nibble pair and every possible signed Q8 code.
u=np.arange(256,dtype=np.uint32)[:,None]
q=np.arange(-128,128,dtype=np.int32)[None,:]
n=u.astype(np.int32)
for got,ref in [(u<<4,n&15),(u&240,n>>4)]:
 expected=np.where(ref>=8,ref-16,ref)
 assert np.array_equal(got.astype('i1').astype('i4')*q,expected*q*16)
# Permute words as in device perm8(s0,s1,sel), low bytes are from s1.
x=np.arange(128,dtype=np.uint8).reshape(16,8)
for parity,code in enumerate((0x06040200,0x07050301)):
 assert np.array_equal(x[:,[(code>>(8*i))&7 for i in range(4)]],x[:,parity::2])
for split in (1,2,4):
 indices=[b*split+s for s in range(split)for b in range(4//split)]
 assert sorted(indices)==list(range(4))
for m in (15,20,30):
 runs=[2 if m==15 and t<5 else m//10 for t in range(10)]
 assert sum(runs)==m
 for split,cols in ((1,128),(2,64),(4,64)):
  for n in (32768,16384):
   assert n%cols==0 and split*cols>=max(runs)*32
   assert max((j*cols+i//split) for j in range(n//cols) for i in range(split*cols))==n-1
assert (250880*10-1)<2**24 and 250880*10*68<2**32
assert 128*128*8*16==2097152
print('PASS 131072 mixed signed products, 8-byte byte-permutation map, split and grid coverage, exact sum and address bounds')
if len(sys.argv)>1:
 d=Path(sys.argv[1])
 assert d.is_file()
 with d.open('rb') as f:
  h=np.fromfile(f,'<u4',43)
  assert tuple(h[:2])==(30,10) and 240256<=h[2]<=250880
  assert d.stat().st_size==172+30*4*136+int(h[2])*10*68
  positions=h[3:33].reshape(10,3)&((1<<20)-1)
  assert (np.diff(positions,axis=1)==1).all()
  assert len(set(h[3:33]>>20))==10
else:
 positions=np.tile([250007,250008,250009],(10,1))
stages=defaultdict(list)
label=None
for line in (here.parent/'idxwave.log').read_text().splitlines():
 if line.startswith('CLOCKS '):label=int(line.split()[1])
 match=re.search(r'^path rank (\d+) vj_m5n_block_score/(\d+)\s+(\d+) stages\s+([0-9.]+) us',line)
 if match and label==1:
  rank,count,wgs,us=match.groups()
  m={10240:20,5120:20,15360:30,7680:30}[int(count)]
  assert int(wgs)==48
  stages[m,int(rank)].append(float(us)/12/1000)
for m in (20,30):
 base=np.array([sum(stages[m,r]) for r in range(3)])
 assert np.all(base>0)
 coarse=int(np.sum(positions[:,m//10-1]//8+1))*128
 fine=m*2048*9*64
 outputs=m*(32768+16384+2048)*4
 stream=coarse+fine+outputs
 print('M',m,'rank ms',base.round(4).tolist(),'coarse key, fine key, scores and block IDs MB',np.round(np.array([coarse,fine,outputs])*1e-6,3))
 print('minimum modeled stream rate for 0.5 ms',np.round(stream*4e-6/(base-.5),1),'GB/s')
 for bw in (550,650,750,842):
  time=stream*4e-6/bw
  print('modeled GB/s',bw,'4 pairs ms',round(time,4),'remaining upside per rank ms',np.round(base-time,4))
