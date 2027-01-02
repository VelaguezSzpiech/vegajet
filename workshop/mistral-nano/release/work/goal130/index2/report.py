"""Summarize paired score deltas; no three-card claims."""
from pathlib import Path
import collections,sys,statistics
r=collections.defaultdict(dict)
f=Path(sys.argv[1] if len(sys.argv)>1 else 'card.log')
for line in f.read_text().splitlines():
 if not line.startswith('PASS v'):continue
 a=line.split()
 version=a[1][1:];m=int(a[2][1:])
 v={k:float(z)for k,z in (p.split('=')for p in a[3:])}
 assert v['pairs']==41 and abs(v['step_ms']-.004*v['delta_us'])<.000051
 assert m not in r[version]
 r[version][m]=v
assert len(r)in (3,9) and all(set(t)=={15,20,30}for t in r.values())
print('version M15 / M20 / M30 ms from four paired deltas, M20/M30 paired P10, average M15/M20')
for version,t in sorted(r.items(),key=lambda z:-sum(z[1][m]['step_ms'] for m in (15,20))):
 med=[t[m]['step_ms'] for m in (15,20,30)]
 lo=[round(t[m]['p10']*.004,4)for m in (20,30)]
 print(version,med,lo,round(statistics.mean(med[:2]),4))
for m in (15,20,30):
 v=max(r,key=lambda k:r[k][m]['step_ms']);a=r[v][m]
 print('best M',m,v,'us',a['base_us'],a['test_us'],'ms',a['step_ms'],'P10..P90',*[round(a[k]*.004,4) for k in ('p10','p90')])
