# Descriptive comparison across layers. This is not a new speed arm.
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,collections,numpy as np
trace=collections.defaultdict(list)
for line in Path(sys.argv[1]).open():
 if not line.startswith('MOE_TRACE '):continue
 _,a,m,l,i,n,data=line.split();a,m,l,i,n=map(int,(a,m,l,i,n))
 if a:continue
 ds=[int(data[j:j+4],16) for j in range(0,n*22,22)];u=len(set(ds))-1;tasks=n-(m+7)//8
 trace[m,l].append([tasks,tasks-u])
for m in [30,16]:
 times={}
 for a in range(2):
  for line in Path(f'plans11/timing{a}.{m}.tsv').read_text().splitlines():
   l,k,u0,u1,u2=line.split();l=int(l)
   kind='up' if '_up' in k else 'dn' if '_dn' in k else 'rest'
   times[m,a,l,kind]=float(u1)
 for kind in ['up','dn']:
  bands=[(0,24,4),(24,40,5)] if kind=='up' else [(0,16,5),(16,40,6)]
  for lo,hi,fmt in bands:
   x=np.array([np.mean(trace[m,l],axis=0) for l in range(lo,hi)])
   y=np.array([[times[m,a,l,kind] for a in [0,1]] for l in range(lo,hi)])
   d=y[:,0]-y[:,1];print(m,kind,fmt,'mean saved %.3f us, faster layers %d/%d, repeat range %.2f-%.2f'%(d.mean(),sum(d>0),len(d),min(x[:,1]),max(x[:,1])))
   for label,xx in [('repeat only',x[:,1:]),('task/repeat',x)]:
    z=np.column_stack([np.ones(len(d)),xx]);p=np.linalg.lstsq(z,d,rcond=None)[0];res=d-z@p
    stderr=np.sqrt(np.diag(np.linalg.inv(z.T@z))*np.sum(res**2)/(len(d)-z.shape[1]))
    print(label,'intercept/slopes',p.round(3),'se',stderr.round(3),'R2',round(1-np.var(res)/np.var(d),3))
