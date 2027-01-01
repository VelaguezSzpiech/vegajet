import os,json,struct
from collections import defaultdict, Counter
from pathlib import Path
w=Path(os.environ['W'])
with open('../production/fixture/private.bin','rb') as f:
 def read():
  n=struct.unpack('I',f.read(4))[0];return list(struct.unpack(f'{n}i',f.read(n*4)))
 ids=[read() for _ in range(10)]
d=defaultdict(list)
for l in open(w/'sparse7.log'):
 if l.startswith('ARMGO '):key=tuple(map(int,l.split()[1:]))
 if l.startswith('RECALL'):break
 if l.startswith('VJ_M5N_RESULT '):d[key].append(json.loads(l.split(' ',1)[1]))
v=set(map(int,open('../wave/freq64.ids')))
for side in [1,3]:
 group=d[250007,side,2,5][:10]
 print(side,'outside',sum(x not in v for r in group for x in r['ids']))
 for width in [1,2,3,4,5]:
  stats=Counter()
  for r in group:
   ctx=ids[int(r['id'])][-2048:];index=defaultdict(Counter)
   for i in range(width,len(ctx)):index[tuple(ctx[i-width:i])][ctx[i]]+=1
   for j,x in enumerate(r['ids']):
    k=tuple(ctx[-width:]); a=index[k]
    if j>1 and a:
     stats['probe']+=1;stats['hit']+=a.most_common(1)[0][0]==x;stats['uni']+=len(a)==1;stats['unihit']+=len(a)==1 and x in a
    ctx.append(x);a[x]+=1
  print(width,stats)
