from pathlib import Path
import numpy as np
from collections import defaultdict
samples=defaultdict(list)
trials=defaultdict(list)
raw=None
for line in Path('../q8.log').read_text().splitlines():
 if line.startswith('ARMGO '):
  n,i,k,p=map(int,line.split()[1:]);raw=(i if n>=249984 and k==2 and p==0 else None)
  continue
 if line.startswith('RECALL') or line.startswith('TEACH '):break
 if raw is not None and line.startswith('STEP '):
  _,step,active,m,y,v,d,ts=line.split()
  if int(active)!=10:continue
  samples[raw,int(m)].append(float(v))
  trials[raw].append((float(v),float(d),int(m),int(y)/10))
print('Ten active only, ABBA gated K2, Q8. Counts and medians are conditional on chosen width.')
print('width n0 n1 median0 median1 observed_delta')
for m in range(10,31):
 x,y=samples[0,m],samples[1,m]
 if not (x and y):continue
 print(m,len(x),len(y),*(f'{a:.3f}' for a in (np.median(x),np.median(y),np.median(x)-np.median(y))))
for i,r in trials.items():
 a=np.array(r)
 print('side',i,'rounds',len(r),'mean verify/draft/M/yield',np.mean(a,axis=0),'fraction >=24',np.mean(a[:,2]>=24))
