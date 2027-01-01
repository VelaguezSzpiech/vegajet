#!/usr/bin/env python3
"""Validate @gateN-0 on the actual 3 x 42 launch lists. No change on sparse layers."""
from pathlib import Path
import struct,sys
from collections import Counter
rows=[s.split() for s in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines()]
for n in map(int,sys.argv[1:]):
 count=Counter()
 for r in range(3):
  mem=[(int(p[2]),int(p[3])) for p in rows if p[0]=='MEM' and int(p[1])==r]
  def need(a,size):assert a and any(b<=a and a+size<=b+sz for b,sz in mem),(r,l,a,size)
  for l in range(42):
   launches=[p for p in rows if p[0]=='LAUNCH' and int(p[1])==r and int(p[2])==l]; q=next(p for p in launches if p[3]=='vj_hy41_lin_in4');g=next(p for p in launches if p[3]=='vj_hy41_lin_query');a=bytes.fromhex(q[8]);b=bytes.fromhex(g[8]);
   x,ns=struct.unpack_from('<QI',a);nh,sp=struct.unpack_from('<II',b,56);w,x2,y,t=struct.unpack_from('<QQQI',b,96);assert x2==x and t==nh*4
   if sp:assert ns==3;count['unchanged']+=1;continue
   assert 0<n<t and n<80 and ns==2 and int(q[5])==25 and struct.unpack_from('<2I',a,16)==(16,25)
   need(x,3072*4);need(w,t*48*4352);need(y,t*256)
   # For both paths each gate tile is still four sums x 12 records.
   orig=[(w+i*4352,y+(i//48)*256) for i in range(48*t)]
   split=[]
   for first,last in ((0,n),(n,t)):
    for tile in range(first,last):
     for part in range(4):
      for j in range(12):split.append((w+((tile*48)+(part*12+j))*4352,y+tile*256))
   assert split==orig and int(g[5])-n>0
   count['window']+=1
 assert count==Counter(window=90,unchanged=36)
 print('PASS @gate%d-0'%n,dict(count),'gate coverage and input/output extents')
