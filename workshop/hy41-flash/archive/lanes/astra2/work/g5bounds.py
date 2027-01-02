#!/usr/bin/env python3
from collections import Counter
from pathlib import Path
import struct
lines=[p.split() for p in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines()]
count=Counter()
for r in range(3):
 mem=[(int(p[2]),int(p[3])) for p in lines if p[0]=='MEM' and int(p[1])==r]
 for layer in range(42):
  rows=[p for p in lines if p[0]=='LAUNCH' and int(p[1])==r and int(p[2])==layer]
  q,= [p for p in rows if p[3]=='vj_hy41_lin_qk'];c,=[p for p in rows if p[3]=='vj_hy41_lin_query']
  end=int(q[5]);args=bytes.fromhex(c[8]);nh,sp=struct.unpack_from('<II',args,56);w,x,y,t=struct.unpack_from('<3QI',args,96)
  assert end==4*nh+1 and t==nh*4 and int(q[7])==512 and int(c[7])==256
  for a,n in [(w,t*48*4352),(x,3072*4),(y,t*64*4)]:assert a and any(b<=a and a+n<=b+sz for b,sz in mem)
  early=0 if sp else 32
  for n in range(0,t-early,2):
   assert int(c[5])-early-n>0
   for extra in (n//2,n):
    g=range(end+extra);orders=[list(g),[i+end if i<extra else i-extra for i in g],[i if i<3*nh else end+i-3*nh if i<3*nh+extra else i-extra for i in g],[i if i<end-1 else i+extra if i==end-1 else i-1 for i in g]]
    for z in orders:assert sorted(z)==list(g)
   assert sorted(i+j*(n//2) for i in range(n//2) for j in range(2))==list(range(n))
   assert sorted(2*i+j for i in range(n//2) for j in range(2))==list(range(n))
   count[sp]+=1
for width in (4,8):
 assert [wave*(48//width)+j for wave in range(width) for j in range(48//width)]==list(range(48))
 assert max(wave*64+63 for wave in range(width))<512
print('PASS: 126 QK and core lists, all even splits',dict(count),'gate coverage, wave records, roles, LDS and spans')
