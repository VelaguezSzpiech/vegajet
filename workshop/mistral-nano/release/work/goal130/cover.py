from pathlib import Path
import os,json,struct
from collections import defaultdict, Counter
w=Path(os.environ['W'])
exec((w/'sfxprobe.py').read_text().split('for side in')[0])
legacy=list(map(int,open('../wave/freq64.ids')))
assert len(legacy)==len(v)==65536 and sorted(legacy)==legacy
ext=[t for t in range(262144) if t not in v]
rare={t:i for i,t in enumerate(ext)}
rows=[]
for k in range(3):
 n=[21856,21856,21824][k]
 base=21856*k
 rows+=legacy[base:base+n]+ext[k::3]
 for t in ext[k::3]:assert rows[87392*k+n+rare[t]//3]==t
assert len(set(rows))==len(rows)==262144
for side in [1,3]:
 group=d[250007,side,2,5][:10]
 counts=Counter()
 for r in group:
  prompt=ids[int(r['id'])]
  pool=[[] for _ in range(3)]
  def add(x):
   if x not in rare:return
   p=pool[rare[x]%3]
   if x not in p:p.append(x)
   if len(p)>64:p.pop(0)
  for t in prompt[-4096:]:add(t)
  prev=set(sum(pool,[]))
  for x in r['ids']:
   if x not in v:
    counts['out']+=1
    counts['prompt']+=x in prev
    counts['live']+=x in pool[rare[x]%3]
    counts['98272']+=rare[x]<10912*3
    counts['163840']+=rare[x]<32768*3
   add(x)
 print(side,counts)
