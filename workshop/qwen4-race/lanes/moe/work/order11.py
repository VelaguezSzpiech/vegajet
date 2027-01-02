# Compare captured launch order with deterministic row-major issue of the planner, holding IDs fixed.
import sys,collections,statistics
from pathlib import Path
idx=Path('idx').read_bytes()
A=collections.defaultdict(list)
def describe(a,m,seq):
 c=collections.Counter();last={};dist=[]
 for j,(e,count) in enumerate(seq):
  if e in last:dist.append(j-last[e])
  last[e]=j
  c[j%(m*2)]+=count
 A[a,m].append((sum(t for e,t in seq[:8]),sum(t for e,t in seq[-8:]),max(c.values()),sum(dist)/len(dist),len(seq)))
def predict(name,m,picks):
 slots=collections.defaultdict(list)
 for i,e in enumerate(picks):slots[e].append(i)
 chunks=[(v[i],e,min(8,len(v)-i)) for e,v in slots.items() for i in range(0,len(v),8)]
 shared=[(65535,min(m-i,8)) for i in range(0,m,8)]
 describe(name+' index',m,[(e,n)for _,e,n in sorted(chunks)]+shared)
 describe(name+' grouped',m,shared+[(e,n)for _,e,n in sorted(chunks,key=lambda z:(len(slots[z[1]])==1,slots[z[1]][0],z[0]))])
for m in (30,16):
 for l in range(40):predict('CPU proxy',m,idx[l*512:l*512+8*m])
for line in Path(sys.argv[1]).open():
 if not line.startswith('MOE_TRACE '):continue
 _,a,m,l,i,n,data=line.split();m=int(m);picks=[None]*(8*m);seq=[]
 for j in range(0,len(data),22):
  e=int(data[j:j+4],16);count=int(data[j+4:j+6],16);pack=int(data[j+6:j+14],16)+(int(data[j+14:j+22],16)<<32);seq.append((e,count))
  if e<256:
   for k in range(count):picks[(pack>>(8*k))&255]=e
 describe('GPU '+a,m,seq)
 if a=='0':predict('real picks',m,picks)
for (a,m),v in sorted(A.items()):print(a,m,'first8/last8/peak/reuse distance/tasks',*(round(statistics.mean(z),2) for z in zip(*v)))
