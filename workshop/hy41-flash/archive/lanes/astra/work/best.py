"""Score a per-format, fixed-geometry module substitution, never a per-rank mix."""
from pathlib import Path
import itertools, numpy as np
import meter
controls={}
for line in Path('CLIMB.tsv').read_text().splitlines()[1:]:
 _,v,_,x,b,_,version=line.split('\t')
 if version!=meter.card.VERSION:continue
 if b!='equal' or v.split('_')[0]!='768':continue
 data=np.zeros((3,3));seen=set()
 log=next(p for p in (Path(prefix+v+'.log') for prefix in ['replay7-','meter-']) if p.exists() and version in p.read_text())
 for l in log.read_text().splitlines():
  if not l.endswith(' equal'):continue
  layer,c,d,n,old,new,bits=l.split();c=int(c);i=[18,21,23].index(int(d));assert (c,i) not in seen;seen.add((c,i));data[i,c]=int(n)*(meter.normalize(float(new),c)-meter.normalize(float(old),c))
 if len(seen)==9:controls[v]=data
base=np.zeros(3)
for l,g,u,d,k in meter.pairs:
 for c in range(3):
  with np.load(meter.cache/f'{meter.prefix}.{l}.{c}.npz') as r:base[c]+=k*meter.normalize(float(r['a']),c)+{3:7,10:11,36:23}.get(l,0)*meter.normalize(float(r['b']),c)
for v,delta in controls.items():print(v,'deltas by format (worst after substitution)',np.max(base+delta,axis=1)-max(base))
x,v=min((max(base+sum(controls[n][i] for i,n in enumerate(t))),t) for t in itertools.product(controls,repeat=3))
print('SIMULATED',v,'score',x,'gain',max(base)-x)
