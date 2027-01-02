# Approximate peer skew by comparing the durations of the same exchange.
from collections import defaultdict
from statistics import mean
import re
rows=defaultdict(dict)
for line in open('../../swarm/log/table2.log'):
 m=re.search(r'^MRI layer=(\d+) part=site_(attn|moe):vj_q4_ar_stripe card=(\d+) us=([\d.]+).*case=(16|30)x1',line)
 if not m:continue
 l,site,r,d,n=m.groups(); kind='experts' if site=='moe' else ('full' if int(l)%4==3 else 'linear')
 rows[int(n),kind,int(l)][int(r)]=float(d)
for n in (30,16):
 for kind in ('linear','experts','full'):
  x=[v for (k,name,_),v in rows.items() if k==n and name==kind]; assert len(x)==(40 if kind=='experts' else 30 if kind=='linear' else 10)
  print(n,kind,'time w/stamps',*[round(mean(z[r] for z in x),2) for r in range(3)],'min',round(mean(min(z.values()) for z in x),2))
  if kind=='linear':
   skew=[min(z[0],z[2])-z[1] for z in x]; hide=(((n-1)//8)*8*4160/6500)-(2.39 if n==30 else 1.06)
   print('  mean skew proxy',round(mean(skew),2),'us, DERIVED tx gain ceiling',round(30*hide),'us; also cap by skew',round(sum(max(0,min(s,hide)) for s in skew)),'us')
