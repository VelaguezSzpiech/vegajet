"""Estimate fixed work from measured compact VALU and archived IDs."""
import csv,statistics,collections
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
arch=base.parent.parent/'ten100.xSt4H2'
samples=[]
with open(arch/'blk10.bin','rb') as f:
 while h:=f.read(4):
  m=int.from_bytes(h,'little')
  ids=np.fromfile(f,'i',m*10)
  assert len(f.read(m*(768+96)))==m*(768+96)
  t=4 if m<18 else 8
  groups=[min(t,int(v)-i)for v in np.bincount(ids) for i in range(0,v,t)]
  pads=sum(v+(v%2 if v>1 else 0)for v in groups)
  samples.append((m,len(groups),pads))
k=-1
meas=collections.defaultdict(list)
for r in csv.DictReader(open(next((arch/'expm1').glob('*/*counter*.csv')))):
 if r['Counter_Name']!='SQ_INSTS_VALU':continue
 j=int(r['Kernel_Id'])
 if j==1:k+=1
 if j not in (8,10,14,15):continue
 s=k//2
 side=int(j in (10,15))
 d=int(r['Grid_Size'])//int(r['Workgroup_Size'])//(3 if side else 22)
 assert d==samples[s][0]*10
 meas[side,s].append(int(float(r['Counter_Value'])))
for side in (0,1):
 y=np.array([statistics.median(meas[side,s]) for s in range(len(samples))])
 x=np.array(samples,dtype=float)
 print(('up','down')[side],'M nitems padded_products SQ_INSTS_VALU')
 for row,v in zip(samples,y):print(*row,int(v))
 for mask in (np.ones(len(samples),bool),x[:,0]<18,x[:,0]>=18):
  u=x[mask,1:];v=y[mask]
  fit=np.linalg.lstsq(u,v,rcond=None)[0];res=(u@fit-v)/v
  print('n',len(u),'fit fixed, per token',np.round(fit,2),'max relative error',round(abs(res).max(),5),'fixed/token',round(fit[0]/fit[1],3))
