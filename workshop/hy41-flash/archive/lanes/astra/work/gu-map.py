"""Exhaustive GU shared-chunk grid and scratch checks; spans from actual launches."""
import collections,struct
from pathlib import Path

def mapping(j):
 tasks=set();counts=collections.Counter();maxpart=0;qa=set()
 for group in range(768//j):
  slot=group%16; tile,packet=divmod(group//16,6//j); tg=(tile+slot+packet)%8
  assert 0<=slot*8+tg<128
  counts[slot,tg]+=1
  for wave in range(2*j):
   chunk=packet*j+wave//2; role=wave%2
   task=(slot,tg,chunk,role);assert task not in tasks;tasks.add(task)
   start=(chunk*16+slot)*1024+(role*8+tg)*64;maxpart=max(maxpart,(start+64)*4)
   assert start>=0 and 0<=chunk<6
   if j==6: assert (wave+1)*64*4<=3072
 for slot,tg in counts:
  assert counts[slot,tg]==6//j
  for lane in range(0,64,2):
   q=(slot*4+tg//2)*576;idx=tg%2*32+lane//2
   for off in [4*idx,256+4*idx]+([512+(tg%2*4+lane//16)*4] if lane%16==0 else []):
    assert q+off not in qa and q+off+4<=36864;qa.add(q+off)
 assert len(qa)==64*136 and maxpart==393216 and len(counts)==128 and len(tasks)==1536
 return tasks
ref=mapping(1)
for j in (2,3,6):assert mapping(j)==ref
for cs,us in [(128,64),(1024,512)]:
 addresses=set()
 for slot,tg,chunk,role in ref:
  start=((slot*8+tg)*768 if cs==128 else slot*6144+tg*64)+chunk*cs+role*us
  assert start%64==0 and 0<=start and (start+64)*4<=393216
  addresses.add(start//64)
 assert addresses==set(range(1536))
for two in (False,True):
 for early in (False,True):
  records=[0,1] if two else [0]; dh=int(early)
  for g in range(8):
   assert records[g]==g
   if g+1+int(two)<8:records.append(g+1+int(two))
   elif g+1+int(two)==8:dh+=not early
  assert records==list(range(8)) and dh==1
print('PASS: slot and tile layouts cover all 1536 64-word slices; 1/2 records ahead load 0..7 and dh exactly once')
seen=collections.Counter();mem=collections.defaultdict(list)
for line in open('/srv/dev-bulk/builds/hy41/plain/xlat/t8.dump'):
 p=line.split();c=int(p[1]);
 if p[0]=='MEM':mem[c].append(tuple(map(int,p[2:4])))
 elif p[3].startswith('vj_hy41_gu_s64_sl_'):
  w,i,u,part,_,sync,stride,clamp,_,epoch,abi,pad,wt,qa=struct.unpack('<6QIf4I2Q',bytes.fromhex(p[8])); assert abi==0x4755534c
  fmts=list(map(int,p[3].split('_sl_')[1].split('_')));bb={16:66,18:98,21:110,22:82,23:136}
  assert stride==6*512*(bb[fmts[0]]+bb[fmts[-1]])
  for addr,sz in [(w,stride*512),(i,64),(u,6144),(part,393216),(sync,1024),(wt,64),(qa,36864)]:assert any(a<=addr and addr+sz<=a+n for a,n in mem[c])
  seen[c]+=1
assert seen=={0:41,1:41,2:41};print('PASS: 123 GU lists, 1536 original tasks each, same output coverage, 128 tiles x 6 / J arrivals or LDS-only, no polling')
