"""What if all per-nt padding, all sorting and new specializations were free?"""
from grid import *
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
 from pmcost import meas,samples
def fixed(m,side):
 mask=np.array([i for i,(w,_,_) in enumerate(samples) if (w<18)==(m<18)])
 u=np.array(samples,dtype=float)[mask,1:]
 v=np.array([np.median(meas[side,s]) for s in mask])
 coef=np.linalg.lstsq(u,v,rcond=None)[0]
 return coef[0]/coef[1]
def test(m):
 data=route_data(m)
 des=np.array([int(t) for l in open(parent/'step0.log') if l.startswith(f'EXPERT {m} ') for t in l.split()[2:]])
 uq=np.unique([u for u,n in data]); nearest=uq[np.abs(uq[:,None]-des).argmin(axis=0)]
 counts=collections.Counter(u for u,n in data)
 weight=np.array([np.sum(nearest==u)/counts[u] for u,n in data])
 up,down=(53.74,82.99) if m==20 else ((34.46+53.74)/2,(39.12+82.99)/2)
 total=np.zeros(6)
 for side,(occ,tiles,us) in enumerate([(360,22,up),(60,3,down)]):
  f=fixed(m,side)
  v=[]
  for u,n in data:
   c=[(t+(t%2 if t>1 else 0))+f for t in n]
   z=[t+f for t in n]
   b=length(occ,c,tiles)
   order=length(occ,sorted(c,reverse=True),tiles)
   nopad=length(occ,z,tiles)
   cheap=length(occ,sorted(z,reverse=True),tiles)
   v.append([b,order,nopad,cheap,sum(z)*tiles/occ,sum(c)*tiles/occ])
  v=np.array(v)
  est=np.average(v,axis=0,weights=weight)
  print('M',m,'side',side,'fixed per token from SQ_INSTS_VALU',round(f,3))
  arr=us*28e-3*(1-est/est[0])
  print('baseline, sorted, zero pad, both, continuous lower bound (both), continuous lower bound (current)',np.round(arr,4))
  total+=arr
 print('total',np.round(total,4))
 return total
a=test(15);b=test(20)
print('weighted 558 M15/M20',np.round((a*247+b*311)/558,4))
