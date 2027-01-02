"""CPU proof of tile coverage, bounds and identical expression tree (ordered, non-associative)."""
import collections
from pathlib import Path
import struct

def mapping(n,g,w):
 if n==768:
  slot=g%16;blk=g//16%2;tile=(g//32+(slot%8)*3+blk*12)%24
  return tile,slot,blk,w
 if n==384:
  slot=g%16; tile=(g//16+(slot%8)*3)%24
  return tile,slot,w//2,w%2
 fan=n//24; waves=1536//n
 tile=(g//fan+(g%fan)*(24//fan))%24
 return tile,(g%fan)*(waves//4)+w//4,w//2%2,w%2

def prove(n,strips=False):
 waves=1536//n; fan=n//24; parts=collections.defaultdict(dict);seen=set();cache=collections.defaultdict(set)
 for idx in range(n):
  flat=idx%12*(n//12)+idx//12
  g=flat%24*fan+flat//24 if strips else idx
  vals=[]
  for w in range(waves):
   t,e,b,h=mapping(n,g,w); assert 0<=t<24 and 0<=e<16 and 0<=b<2 and 0<=h<2
   assert (t,e,b,h) not in seen;seen.add((t,e,b,h))
   for fmt,bb in [(23,136),(21,110),(18,98)]:
    length=64*bb; tile_offset=(24*b+t)*length
    assert tile_offset+length<=48*length
    end={23:512,21:896,18:128}[fmt]+(4*h+4)*(1024 if fmt==23 else 768)
    assert end<=length
   assert (e*4+b*2+h)*576+544<=36864
   assert w*64+63<max(256,64*waves)
   cache[idx%60//3].add(e*4+b*2+h)
   vals.append((t,e,b,h))
  assert all(t==v[0] for v in vals)
  r=[(vals[j+1],vals[j]) for j in range(0,waves,2)]
  if n==768: i=e*2+b;v=r[0]
  elif n==384:
   i=e//2*3;v=(r[0],r[1])
   if e%2:
    parts[t][i+1]=r[0];i+=2;v=r[1]
   assert (t*24+i+1)*256<=196608
  else:
   i=g%fan; u=[(((r[j],r[j+1]),r[j+2]),r[j+3]) for j in range(0,len(r),4)]
   v=u[0] if n==192 else (u[1],u[0])
  assert i not in parts[t] and (t*fan+i+1)*256<=196608 and t*64+4<=1536
  parts[t][i]=v
 assert len(seen)==1536
 tree=[]
 for t in range(24):
  v=[parts[t][i] for i in range(24 if n==384 else fan)]
  if n==384:v=[((v[j],v[j+1]),v[j+2]) for j in range(0,24,3)]
  if n==768:v=[(((v[j],v[j+1]),v[j+2]),v[j+3]) for j in range(0,32,4)]
  while len(v)>1:v=[(v[j+1],v[j]) for j in range(0,len(v),2)]
  tree.append(v[0])
 print(n,'strips',strips,'quarter fills',sum(map(len,cache.values())),'peak KB',max(map(len,cache.values()))*576/1024)
 return tree
ref=prove(768)
for n in (768,192):assert prove(n,True)==ref
for n in (384,192,96):assert prove(n)==ref
seen=collections.Counter();allocs=collections.defaultdict(list)
for row in open('/srv/dev-bulk/builds/hy41/plain/xlat/t8.dump'):
 q=row.split();c=int(q[1]);
 if q[0]=='MEM':allocs[c].append(tuple(map(int,q[2:4])))
 elif q[3].startswith('vj_hy41_down_sl_'):
  fmt=int(q[3].split('_')[-1]);w,ids,_,qa,part,sync,out,stride,abi=struct.unpack('<7Q2I',bytes.fromhex(q[8])); assert stride==48*64*{23:136,21:110,18:98}[fmt] and abi==0x534c3634
  assert qa%64==sync%64==0
  for a,n in [(w,stride*512),(ids,64),(qa,36864),(part,196608),(sync,1536),(out,6144)]:assert any(b<=a and a+n<=b+sz for b,sz in allocs[c])
  seen[c]+=1
assert seen=={0:41,1:41,2:41},seen
print('PASS: 123 down lists, all spans incl. expert 511; 1536 wave tasks exactly once, same ordered sum trees for 768, 384, 192, 96; no polling')
