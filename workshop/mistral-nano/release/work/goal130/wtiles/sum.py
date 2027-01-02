from collections import defaultdict
from pathlib import Path
import json
d=defaultdict(list)
for l in open('power.log'):
 s=l.split()
 if not s or s[0]!='PASS':continue
 shape=Path(s[1]).stem[6:]
 assert float(s[6])==0 and float(s[9].split('=')[-1])>=0.995
 d[shape,int(s[2])].append((float(s[8].split('=')[-1]),s[5],float(s[3]),float(s[4]),float(s[10].split('=')[-1]),float(s[11].split('=')[-1])))
assert len(d)==21 and sum(map(len,d.values()))==309
count=[12,20,28,8,28,4,1]
for m in [15,20,30]:
 sums=[0,0,0]
 for i,shape in enumerate(sorted(set(k[0] for k in d))):
  best=max(d[shape,m])
  save,var,a,b,lo,hi=best
  print(m,count[i],shape[:25],var,a,b,save,round(save*count[i]/1000,4))
  for j,x in enumerate((save,lo,hi)):sums[j]+=max(x,0)*count[i]
 print('Optimistic M',m,*[round(x/1000,6) for x in sums])
telemetry=[json.loads(s) for s in open('power.jsonl')]
print('peak GiB junction HBM',max(max(x[1]) for x in telemetry),*[max(max(t[j] for t in x[2].values()) for x in telemetry) for j in (0,1)])
