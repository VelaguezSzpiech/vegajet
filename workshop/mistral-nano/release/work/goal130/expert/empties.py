"""Cross-check inactive-group costs from equal-work past limits using PMCs."""
import csv,glob,collections,itertools,statistics
from pathlib import Path
base=Path(__file__).resolve().parent
arch=base.parent.parent/'ten100.xSt4H2'
results=collections.defaultdict(list)
item_counts={}
for l in open(arch/'pulA.log'):
 if not l.startswith('PASS '):continue
 _,n,m,side,p,lim,b,c,d,items=l.split()
 item_counts[int(n)]=int(items)
 if int(lim)>=int(items):results[int(n),int(side),int(p)].append((int(lim),float(d)))
f=next((arch/'expm1').glob('*/*counter*.csv'))
k=-1
meas=collections.defaultdict(dict)
for r in csv.DictReader(open(f)):
 q=int(r['Dispatch_Id'])
 if r['Kernel_Id']=='1' and r['Counter_Name']=='SQ_WAVES':k+=1
 if r['Kernel_Id'] not in ('9','11','12','13','16','17'):continue
 j=int(r['Kernel_Id'])
 side=int(j!=9);p={9:1,11:1,12:2,13:3,16:1,17:2}[j]
 cap=int(r['Grid_Size'])//int(r['Workgroup_Size'])//(3 if side else 22)
 if cap<item_counts[k//2]:continue
 m=meas[k//2,side,p,cap,q]
 m[r['Counter_Name']]=int(float(r['Counter_Value']))
 m['us']=(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e3
pmc=collections.defaultdict(list)
for (s,side,p,cap,q),r in meas.items():pmc[s,side,p,cap].append(r)
slopes=collections.defaultdict(list)
def slope(values):
 return statistics.median((y2-y1)/(x2-x1)for(x1,y1),(x2,y2)in itertools.combinations(values,2))
for (s,side,p),data in sorted(results.items()):
 m=statistics.median
 med={cap:{key:m(r[key] for r in pmc[s,side,p,cap]) for key in ('SQ_WAVES','SQ_INSTS_VALU','TCC_MISS','SQ_LDS_BANK_CONFLICT','us')} for cap,_ in data}
 assert len(data)>=2 and all(r['SQ_WAVES']==cap*(48 if side else 88) for cap,r in med.items())
 lo,hi=min(med),max(med)
 costpa=-slope(data)
 costpm=slope([(cap,r['us'])for cap,r in med.items()])
 gaps=[med[hi][k]-med[lo][k]for k in ('SQ_WAVES','SQ_INSTS_VALU','TCC_MISS','SQ_LDS_BANK_CONFLICT')]
 print('capture',s,'side',side,'strip',p,'caps',lo,hi,'wave/VALU/TCCmiss/conflict differences',gaps,'us/empty path',round(costpa,4),round(costpm,4))
 slopes[side].append((costpa,costpm))
for pos in (0,1):
 rates=[]
 for side in (0,1):
  x=sorted(r[pos]for r in slopes[side]);v=statistics.median(x)
  print('rate source',('41 host pairs','PMC timestamps')[pos],'side',side,'median',round(v,5),'range',round(min(x),4),round(max(x),4))
  rates.append((max(v,0),max(x)))
 for m,active in [(15,70.003),(20,74.214)]:
  print('M',m,'zero all empties, ms/step extrapolation median/max measured slope',[round((m*10-active)*28e-3*sum(v[j] for v in rates),4)for j in (0,1)])
