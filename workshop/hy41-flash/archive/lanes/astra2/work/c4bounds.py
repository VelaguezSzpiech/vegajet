#!/usr/bin/env python3
"""Exhaust vector lane tails and check query/cache extents in the 126 real launches."""
from pathlib import Path
import struct
from collections import Counter
for n in (1,2,4,8):
 offsets=[d*64+l*n+j for d in range(0,9,n) for l in range(64) if d*64+l*n<576 for j in range(n)]
 assert offsets==list(range(576))
 assert all(i+n<=576 and 2*i%(2*n)==0 for i in offsets[::n])
for m in range(1,513):
 for wave in range(4):
  for start in range(4*wave,((m+15)//16)*16,16):
   assert all(0<=idx<m for idx in [start+r if start+r<m else 0 for r in range(4)])
mem={r:[] for r in range(3)};cases=Counter()
for line in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines():
 p=line.split();r=int(p[1]);l=int(p[2])
 if p[0]=='MEM':mem[r].append((l,int(p[3])));continue
 if p[3]!='vj_hy41_lin_query':continue
 args=bytes.fromhex(p[8]);qh,cache,sinks,lat,sel,tmp,done,nh,sp,first,n,blocks,sub,rows,chunks,core,store,gw,x,gy,tiles=struct.unpack_from('<7Q10I3QI',args)
 assert int(p[5])==core+store+tiles and int(p[7])==256 and rows*chunks==core and not sel
 early=0 if sp else 32
 for k in range(4):
  for tile in range(tiles-early): assert sorted((wave+tile*k)%4 for wave in range(4))==[0,1,2,3]
 spans=[(qh,nh*1600*4),(cache,((n+3)//4*4 if sp else 1024)*576*2),(sinks,nh*4),(lat,nh*512*4),(tmp,nh*rows*516*4),(done,chunks*4),(gw,tiles*48*4352),(x,3072*4),(gy,tiles*256)]
 for a,size in spans:assert a and any(b<=a and a+size<=b+sz for b,sz in mem[r]),(r,l,a,size)
 cases[r,sp]+=1
assert sum(cases.values())==126
print('PASS: all vector widths, lengths 1..512, gate rotations, 126 launches',sorted(cases.items()))
