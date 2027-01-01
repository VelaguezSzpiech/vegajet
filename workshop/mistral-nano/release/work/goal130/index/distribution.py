"""Summarize captured score masks and the exact boundary using f32_key."""
from pathlib import Path
import numpy as np
from collections import defaultdict
path=Path(__file__).resolve().parent.parent/'whole/scores.bin'
assert path.stat().st_size==25559184
acc=defaultdict(list)
with path.open('rb') as f:
 for m in (15,20,30):
  for j in (0,1):
   for n in (32768,16384):
    assert tuple(np.fromfile(f,'<u4',3))==(m,n,j)
    x=np.fromfile(f,'<u4',m*n).reshape(m,n)
    for bits in x:
     u=np.where(bits>>31,~bits,bits|np.uint32(1<<31))
     cut=np.partition(u,n-2048)[n-2048]
     tie=int((u==cut).sum());need=int(2048-(u>cut).sum())
     assert 0<need<=tie
     neginf=(bits==0xff800000).sum()
     keep=[int(((u>>s)==(cut>>s)).sum()) for s in (24,16,8,0)]
     acc[m,n].append([neginf,*keep,tie>need])
for (m,n),a in acc.items():
 a=np.array(a)
 print('M',m,'N',n,'rows',len(a),'causal masks range',a[:,0].min(),a[:,0].max(),'mean survivors after each radix digit',np.mean(a[:,1:5],axis=0).round(2).tolist(),'ties split',int(a[:,5].sum()),'max boundary tie',a[:,4].max())
