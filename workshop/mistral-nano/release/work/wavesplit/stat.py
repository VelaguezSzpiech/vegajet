from collections import defaultdict
from statistics import mean
import sys
a=defaultdict(list)
for l in open('bank.log'):
 if l.startswith('ARM '):
  arm=l.split()[1]
 if l.startswith('TAG_MRI '):
  _,w,r,k,ms,_=l.split()
  if k.startswith(('gemv_set','wave64','merge64','pure5','norm64')):
   a[int(w),int(r),arm,k].append(float(ms))
for m in (10,20,30):
 for r in range(3):
  b,c=[{k:mean(x)for (w,rank,aa,k),x in a.items() if aa==arm and w==m and r==rank}for arm in ('stockMRI','bankMRI')]
  old=sum(v for k,v in b.items() if k not in c)
  new=sum(v for k,v in c.items() if k not in b)
  print(m,r,*[round(x,4)for x in [sum(b.values()),sum(c.values()),old,new,old-new]])
