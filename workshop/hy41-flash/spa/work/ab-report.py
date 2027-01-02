#!/usr/bin/env python3
import re,sys,pathlib
root=pathlib.Path('/srv/dev-bulk/builds/hy41/s1227b/spa')
for arg in sys.argv[1:]:
 p=root/arg; s=p.read_text(); print(arg)
 assert 'JUNK CHECK PASS' in s and not re.search(r'AB FAULT|JUNK FAIL|FATAL|REFUSE|FAIL|[1-9][0-9]* outside their buffer',s)
 cases=re.findall(r'^case sw-at-\d+-case(\d+): (\d+) tokens in,',s,re.M)
 assert len(cases)==(73 if 'm2/' in arg else 60),len(cases)
 assert {2047,2048,2049,65536,190463,190464,200000,262144,524288,980144,1048576} <= {int(n) for _,n in cases}
 shape=[{} for _ in range(3)]
 for card,pos,k,n,path in re.findall(r'AB SHAPE card=(\d+) pos=(\d+) width=(\d+) layers=(\d+) path=(\w+)',s):
  card,pos,k,n=map(int,(card,pos,k,n));assert n%12==0 and 1<=k<=4 and 2048<=pos<=1048576-k
  assert path==('direct' if (pos+k-1)//4<=9216 else 'stripe')
  shape[card][pos,k]=n
 assert shape[0]==shape[1]==shape[2]
 for pos in (36860,36864,36865,36867,36868,36872,65536,190463,190464,200000,262144,524288,980144,1048568):
  for k in range(1,5): assert shape[0].get((pos,k)),(pos,k)
 assert shape[0].get((1048575,1))
 if 'm2/' in arg:
  for pos in [2048,2049]:
   for k in range(1,5):assert shape[0].get((pos,k)),(pos,k)
  for k in range(1,5):assert shape[0].get((1048575-k,k)),k
 totals=[tuple(map(int,x)) for x in re.findall(r'AB TOTAL card=\d packets=(\d+) spans=(\d+) direct=(\d+) stripe=(\d+) fused=(\d+) Q5rows=(\d+)',s)]
 assert len(totals)==3 and len(set(totals))==1
 assert totals[0][-2]==sum(shape[0].values()) and totals[0][-1]==sum(k*n for (pos,k),n in shape[0].items())
 matched=int(re.search(r'AB MATCHED (\d+)',s)[1]); assert matched==6*totals[0][-1]
 assert 'outside every buffer of the card: 0 kinds' in s
 print('PASS cases',len(cases),'distinct (position,width)',len(shape[0]),'typed spans',sum(t[1] for t in totals),'sender->receiver pairs',matched)
 print(*re.findall(r'^CHECK launches seen .*|^JUNK: .*|^AB TOTAL card=0 .*',s,re.M),sep='\n')
