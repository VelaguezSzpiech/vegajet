"""Exhaustive role6 address and last-arriver test on trace8 base spans."""
from runpy import run_path
from collections import defaultdict
ref=run_path('gu-map.py')['ref']
seen=set();roles=defaultdict(list);parts=set()
for g in range(256):
 slot=g%16;tg=(g//32+slot)%8;role=g//16%2;tile=slot*8+tg
 assert tile*4+4<=1024
 roles[tile].append(role)
 part=(tile*2+role)*256;assert part not in parts and part+256<=65536;parts.add(part)
 for chunk in range(6):
  task=slot,tg,chunk,role
  assert task not in seen;seen.add(task)
  assert (chunk+1)*256<=1536 and (chunk+1)*1024<=6144
assert seen==ref and len(roles)==128
for t,pair in roles.items():
 assert sorted(pair)==[0,1]
 for seq in [pair,pair[::-1]]:
  visible={};count=0;emit=0
  for role in seq:
   visible[role]=role;count+=1
   if count==2:
    peer=visible[role^1];assert (t*2+(role^1))*256 in parts
    assert ((peer,role) if role else (role,peer))==(0,1)
    emit+=1;count=0
  assert emit==1 and count==0
for gate,up in [(66,66),(82,82),(82,98),(98,98),(110,110),(136,136)]:
 stride=512*6*(gate+up);cover=set()
 for slot,t,c,r in seen:
  size=64*(up if r else gate);start=c*512*(gate+up)+r*512*gate+t*size
  assert 0<=start and start+size<=stride and (slot,start) not in cover
  cover.add((slot,start))
 assert len(cover)==1536
print('PASS role6 grid, full 6-way coverage, both winner orders, offsets, no polling')
