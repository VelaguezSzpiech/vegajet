import os,collections,struct,statistics,numpy as np
from pathlib import Path
ff='DD.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EEDD'
def parse(name):
 with open(name,'rb') as f:
  while True:
   w=f.read(4)
   if not w:return
   m=int.from_bytes(w,'little');assert 9<m<=30,m
   data=np.fromfile(f,'i',40*320).reshape(40,320)[:,:m*10].reshape(40,m,10)
   lg=np.fromfile(f,'f',512*m).reshape(m,-1)
   z=np.fromfile(f,'i1',768*m).reshape(m,-1)
   zs=np.fromfile(f,'f',24*m).reshape(m,-1);assert zs.shape[1]==24
   yield m,data,lg,z,zs
if __name__=='__main__':
 d=collections.defaultdict(list);s=collections.defaultdict(list)
 hh=collections.defaultdict(collections.Counter)
 for step,(m,r,lg,z,zs) in enumerate(parse('route.bin')):
  for i,t in enumerate(ff):
   if t!='E':continue
   ids=r[i].flatten()
   assert np.all((ids>=0)&(ids<512))
   assert all(len(set(row))==10 for row in r[i])
   pop=np.bincount(ids);pop=pop[pop>0]
   stats=np.array([len(pop)]+[int(((pop+n-1)//n).sum())for n in (4,8,10,12,16,20,24,30)]+[sum(pop==1),sum(pop>4),pop.max()])
   hh[m].update(pop)
   d[m].append(stats)
   if i==10:s[m].append((step,stats))
 for m,vec in d.items():
  avg=np.mean(vec,axis=0)
  MB=1376*768*17/16*28*1e-6
  print('M',m,'blocks',len(vec),'mean unique,groups4/8/10/12/16/20/24/30,single,>4,most',np.round(avg,2))
  print('logical GB at M',m,np.round(avg[:9]*MB*.001,3),'GB saved from 4->10',round((avg[1]-avg[3])*MB*.001,3),'at 842GB/s ms',round((avg[1]-avg[3])*MB/842,3))
  print('histogram',sorted(hh[m].items()))
  target=min(s[m],key=lambda t:np.linalg.norm((t[1]-avg)/(avg+1)))
  print('blk10 best fit',target)
