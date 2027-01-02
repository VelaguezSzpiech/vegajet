#!/usr/bin/env python3
import struct,sys
from pathlib import Path
sys.path.insert(0,'../src/tools')
from hy41_sparse_shift import sparse_split
from hy41_gate_score import shift
from collections import Counter
rows=[s.split() for s in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines()]
stats=Counter()
for rank in range(3):
 mem=[(int(p[2]),int(p[3])) for p in rows if p[0]=='MEM' and int(p[1])==rank]
 def need(a,n):assert a>0 and n>0 and any(b<=a and a+n<=b+sz for b,sz in mem),(rank,layer,a,n)
 for layer in range(42):
  lst=[p for p in rows if p[0]=='LAUNCH' and int(p[1])==rank and int(p[2])==layer]
  i,=[p for p in lst if p[3]=='vj_hy41_lin_in4']; c,=[p for p in lst if p[3]=='vj_hy41_lin_query']
  a,b=bytes.fromhex(i[8]),bytes.fromhex(c[8]);sp=struct.unpack_from('<I',b,60)[0]; w,x,y,tiles=struct.unpack_from('<3QI',b,96)
  for n in (range(1,40) if sp else range(1,80)):
   aa,bb=(sparse_split if sp else shift)(a,b,n)
   nx,ns,_,*rest=struct.unpack('<Q2I4I10Q',aa);end=rest[:4];ws=rest[4:8];ys=rest[8:12];norm,qd=rest[-2:]
   assert ns==3+sp and nx==x and end[ns-1]==int(i[5])+n and (ns==4 or end[3]==0xffffffff)
   need(nx,12288);need(norm,4096);need(qd,4160)
   for s in range(ns):
    start=end[s-1] if s else 0;size=end[s]-start
    need(ws[s],size*48*4352);need(ys[s],size*256)
   nw,gx,ny,left=struct.unpack_from('<3QI',bb,96);assert (nw,gx,ny,left)==(w+n*48*4352,x,y+n*256,tiles-n)
   need(nw,left*48*4352);need(ny,left*256)
   assert ws[ns-1]==w and ys[ns-1]==y and int(c[5])-n>0
   for g in range(end[ns-1]):
    selected=sum(g>=cut for cut in end[:3]);assert selected<ns
    folded=end[:3] if g<end[2] else [end[0],end[2],end[3]]
    k=sum(g>=cut for cut in folded[:2]);assert g<folded[2] and k==min(selected,2)
    assert (folded[k-1] if k else 0)==(end[selected-1] if selected else 0)
   stats[sp]+=1
print('PASS 126 real lists: select/fold segments, every weight, output and gate span; window and sparse splits',dict(stats))
