#!/usr/bin/env python3
import struct
from pathlib import Path
from collections import Counter
mem={r:[] for r in range(3)};cases=Counter()
for line in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines():
 p=line.split(); r=int(p[1]);ln=int(p[2])
 if p[0]=='MEM':mem[r].append((ln,int(p[3])));continue
 if p[3]!='vj_hy41_q8s_val':continue
 x,w,gate,o,h,pad=struct.unpack('<4Q2I',bytes.fromhex(p[8]));gx=int(p[5]);assert int(p[7])==256 and int(p[6])==1 and gx==h*4
 for addr,n in [(x,h*512*4),(w,gx*8*4352),(gate,gx*256),(o,gx*256)]:
  assert addr and any(a<=addr and addr+n<=a+sz for a,sz in mem[r]),(r,ln,addr,n)
 orders=[list(range(gx)),list(reversed(range(gx))),[t^((t>>2)&3) for t in range(gx)],[(t%h)*4+t//h for t in range(gx)],[(t>>1)+(t&1)*h*2 for t in range(gx)],[(gx-1-t//2 if t&1 else t//2) for t in range(gx)],[t^1 for t in range(gx)]]
 for order in orders:assert sorted(order)==orders[0]
 for g in range(gx):
  for wave in range(4):
   assert g*8+wave*2+2<=gx*8
   assert (g//4)*512+wave*128+128<=h*512
 cases[r,h]+=1
assert sum(cases.values())==126
for stride in (1,2,4):assert sorted(w//stride*64*stride+l*stride+w%stride for w in range(4) for l in range(64))==list(range(256))
print('PASS: all 126 launch spans, 7 group permutations and 3 LDS layouts',sorted(cases.items()))
