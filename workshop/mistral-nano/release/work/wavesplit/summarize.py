from collections import defaultdict
from statistics import median,mean
import json
a=defaultdict(list);b=defaultdict(list);totals=defaultdict(float);width=None;arm='';tr={}
for l in open('bank.log'):
 if l.startswith('ARM '):
  _,arm,w,_,_,ms,*x=l.split()
  width=int(w[5:])
  if 'MRI' not in arm:a[width,arm].append(float(ms[5:]))
  else:b[width,arm].append([])
 if l.startswith('TAG_MRI '):
  _,w,r,k,ms,_=l.split()
  if r=='0' and k.startswith(('gemv_set','wave64','merge64','pure5','norm64')):
   b[int(w),arm][-1].append(float(ms))
   totals[int(w),arm,k]+=float(ms)
 if l.startswith('GROUP '):
  g=tuple(map(int,l.split()[1:]));tr[g]=[]
 if l.startswith('VJ_M5N_RESULT '):tr[g].append(json.loads(l.split(' ',1)[1]))
for w in (10,20,30):
 print(w,{k:round(mean(v),4)for (m,k),v in a.items()if w==m}, {k:round(mean(map(sum,v)),4)for (m,k),v in b.items() if w==m})
for k,v in totals.items():
 if k[2].startswith(('wave64','merge64','pure5','norm64')):print(k,round(v,5))
for (t,n,d),v in tr.items():
 if not v:continue
 ref={r['id']:r['ids'] for r in tr[0,10,0]}
 dec=max(r['decode_ms']for r in v)
 steps=v[0]['steps_by_rows']
 print(t,n,d,len(v),'ids',sum(sum(x==y for x,y in zip(r['ids'],ref[r['id']]))for r in v),'median',round(median((len(r['ids'])-1)*1000/r['decode_ms']for r in v),3),'avgWidth',round(sum((j+1)*u for j,u in enumerate(steps))/sum(steps),2) if sum(steps) else 0,'yield', round(sum(len(r['ids'])-1 for r in v)/sum(sum(r['k_hist'])for r in v),3),'accepted',sum(r['accepted']for r in v),'hist',list(map(sum,zip(*(r['k_hist']for r in v)))))
