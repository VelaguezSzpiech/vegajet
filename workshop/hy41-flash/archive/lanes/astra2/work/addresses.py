"""Verify role permutation and active extents, independent of instruction simulation."""
import struct
from collections import Counter
from pathlib import Path
mem={r:[] for r in range(3)};cases=Counter()
for line in Path('/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt').read_text().splitlines():
 p=line.split(); r=int(p[1]);l=int(p[2])
 if p[0]=='MEM':mem[r].append((l,int(p[3])));continue
 if p[3]!='vj_hy41_lin_qk':continue
 q,k,qd,rope,part,kv,norm,cache,qa,qn,qr,h,pos,sp,_=struct.unpack('<11Q4I',bytes.fromhex(p[8]))
 assert int(p[5])==h*4+1 and p[6:8]==['1','512'] and 0<h<=32 and pos==100
 old=[('prod',i//3,i%3) for i in range(3*h)]+[('rot',i) for i in range(h)]+[('row',)]
 new=[]
 for g in range(4*h+1):
  if g<h:new.append(('rot',g))
  if (g-h)&0xffffffff<3*h:new.append(('prod',(g-h)//3,(g-h)%3))
  if g==4*h:new.append(('row',))
  assert len(new)==g+1
 assert Counter(new)==Counter(old)
 reverse=[('prod',(4*h-1-g)//3,(4*h-1-g)%3) if h<=g<4*h else t for g,t in enumerate(new)]
 assert Counter(reverse)==Counter(old)
 spans=[(q,h*4*16*4352),(k,h*8*3*4352),(qd,1040*4),(rope,64*4),(part,h*1600*4)]
 if qr:spans.extend([(qa,4096),(qn,4096),(qr,4096)])
 if cache:spans.extend([(kv,576*4),(norm,512*4),(cache,((pos//4+1)*4 if sp else pos+1)*576*2)])
 for a,n in spans:assert a and any(b<=a and a+n<=b+sz for b,sz in mem[r]),(r,l,a,n)
 cases[r,h]+=1
assert sum(cases.values())==126
print('PASS: 126 launch roles bijective, all spans owned',sorted(cases.items()))
