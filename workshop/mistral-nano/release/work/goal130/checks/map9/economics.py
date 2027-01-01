"""Direct sum of STEP fields per replay, independent of the reported rates."""
from pathlib import Path
import math,statistics,collections
W=Path(__file__).resolve().parents[2]
A=collections.defaultdict(list); key=None
for line in open(W/'map9.log'):
 f=line.split()
 if not f:continue
 if f[0]=='ARMGO':
  key=tuple(map(int,f[1:]));buf=[]
 if f[0]=='STEP' and key:buf.append(tuple(map(float,f[1:])))
 if f[0]=='VJ_M5N_LANES' and key:
  assert int(sum(x[3] for x in buf))==2550
  A[key].append(buf);key=None
def price(v,full):
 u=[p for p in v if p[1]==10 or not full]
 return (len(u),sum(t[3] for t in u),sum(t[4]+t[5] for t in u),sum(t[4] for t in u),sum(t[5] for t in u),sum(t[1] for t in u))
def net(b,c,full):
 nr,nb,mb,vb,db,lb=price(b,full);nc,n,mc,vc,dc,lc=price(c,full)
 gain=(mb-mc*(nb/n))/nr
 verify=(vb-vc*(nb/n))/nr
 draft=(db-dc*(nb/n))/nr
 assert math.isclose(verify+draft,gain,abs_tol=1.e-10)
 return gain,verify,draft,mc/nc,n/lc
def flat(x):return [p for u in x for p in u]
def fmt(x):return ','.join('%.4f'%q for q in x)
for key,v in A.items():
 ctx,side,K,pol=key
 if ctx!=250007:continue
 b=A[ctx,side,2,5]
 if not b:continue
 pairs=[net(x,y,True)[0] for x,y in zip(b,v)]
 both=net(flat(b),flat(v),True)
 wall=net(flat(b),flat(v),False)
 print(key,'paired',fmt(pairs),'net,verify,draft,ms,yield',fmt(both),'all rounds',fmt(wall))

