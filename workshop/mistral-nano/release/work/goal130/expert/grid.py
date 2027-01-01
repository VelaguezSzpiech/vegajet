"""Offline screen on archived route IDs, with real unique expert counts as target."""
import os,sys,collections,heapq,math,re
import numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
parent=base.parent
archive=parent.parent/'ten100.xSt4H2'
sys.path.insert(0,str(archive))
from routes import parse,ff
def route_data(m):
 d=[]; t=4 if m<18 else 8
 for M,rows,*_ in parse(archive/'route.bin'):
  if M!=m:continue
  for i,k in enumerate(ff):
   if k!='E':continue
   ids=rows[i].ravel()
   assert np.all((ids>=0)&(ids<512))
   assert all(len(set(row))==10 for row in rows[i])
   pop=np.bincount(ids);pop=pop[pop>0]
   n=[min(t,int(v)-j) for v in pop for j in range(0,v,t)]
   assert sum(n)==m*10
   d.append((len(pop),n))
 return d
def length(occ,groups,tiles):
 q=[0]*occ
 for c in groups:
  for _ in range(tiles): heapq.heapreplace(q,q[0]+c)
 return max(q)
def probe(m,data,fix,up_occ,down_occ):
 up,down=(53.74,82.99) if m==20 else ((34.46+53.74)/2,(39.12+82.99)/2)
 v=[]
 for uniq,n in data:
  p=[t+(t%2 if t>1 else 0) for t in n]
  l=[t if t<=2 else 4 if t<=4 else 8 for t in n]
  c=[t+fix for t in p]
  c0=sum(c)
  vals=[uniq,len(n),sum(p)-10*m,sum(l)-10*m,1-len(n)/(m*10),1-10*m/sum(p),(sum(p)-10*m)/c0,fix*(len(n)-uniq)/c0]
  for occ,tiles,us in [(up_occ,22,up),(down_occ,3,down)]:
   base=length(occ,c,tiles)
   bound=c0*tiles/occ
   oracle=length(occ,sorted(c,reverse=True),tiles)
   rev=length(occ,c[::-1],tiles)
   spread=length(occ,c[::2]+c[1::2],tiles)
   factor=us*28e-3
   vals += [factor*(1-cost/base) for cost in (bound,oracle,rev,spread)]
  v.append(vals)
 return np.array(v)
if __name__=='__main__':
 k=0; d=collections.Counter()
 for l in open(parent/'repeat.log'):
  if l.startswith('ARMGO'):k=l.strip()=='ARMGO 250007 1 1 0'
  if k and l.startswith('STEP ') and int(l.split()[2])==10:d[int(l.split()[3])]+=1
 print('K1 rowdown full-active',d,'total',sum(d.values()))
 for m in (15,20):
  data=route_data(m)
  des=np.array([int(t) for l in open(parent/'step0.log') if l.startswith(f'EXPERT {m} ') for t in l.split()[2:]])
  print('M',m,'archive',len(data),'step0',len(des),'mean',des.mean(),'P50',np.median(des),'P90',np.percentile(des,90))
  for fix,up_occ,down_occ in ((3,360,60),(0,360,60),(6,360,60),(3,240,60),(3,360,60-m)):
   arr=probe(m,data,fix,up_occ,down_occ)
   uq=np.unique(arr[:,0]); nearest=uq[np.abs(uq[:,None]-des).argmin(axis=0)]
   weight=np.array([np.sum(nearest==u)/np.sum(arr[:,0]==u) for u in arr[:,0]])
   def stats(v):
    scale=28e-3*((53.74+82.99) if m==20 else (34.46+39.12+53.74+82.99)*.5)
    print('uniq,nitems,pad slots,extra LDS,empty WG %,dot-only ms,weighted pad ms,fixed duplication ms',np.round([*v[:4],100*v[4],*(scale*v[5:8])],3))
    print('scheduling ms perfect/descending/rev/evenodd up,down,total',np.round([v[8:12],v[12:16],v[8:12]+v[12:16]],3).tolist())
   print('fix',fix,'occ',up_occ,down_occ)
   if fix==3 and up_occ==360 and down_occ==60:
    print('archive raw exact');stats(arr.mean(axis=0))
    print('unique absolute error target',np.mean(abs(des-nearest)),'max archived unique',max(uq))
   print('unique matched estimate');stats(np.average(arr,axis=0,weights=weight))
