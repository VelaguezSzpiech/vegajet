"""One row per counter pair. Durations use matching dispatch IDs within each pass."""
import csv,re,sys,collections
from pathlib import Path
from statistics import median
base=Path(__file__).parent
cold={}
for src in ('dyn1-screen.log','roll1.log'):
 for r in (base.parent/src).read_text().splitlines():
  m=re.match(r'M=(\d+) N=(\d+) S=(\d+) route=0 CPU/(stock|once)/(once|roll)\+guards exact 41 pairs median us ([\d.]+) -> ([\d.]+)',r)
  if not m: continue
  t,n,s,a,b,x,y=m.groups()
  for method,us in [(a,x),(b,y)]:
   k={'stock':'base','once':'once_strip','roll':'roll_strip'}[method]+s
   cold.setdefault((t,s,k),(float(us),int(n)*3072*34//32))
def get(path):
 rows=collections.defaultdict(dict)
 for l in csv.DictReader(path.open()):
  q=rows[l['Kernel_Name'],l['Dispatch_Id']]
  q['ns']=float(l['End_Timestamp'])-float(l['Start_Timestamp'])
  assert q['ns']>0
  q[l['Counter_Name']]=int(float(l['Counter_Value']))
 by=collections.defaultdict(list)
 for (k,i),r in rows.items():by[k].append(r)
 return by
fields=['run','M','S','kernel','SQ_WAVES','TCC_HIT','TCC_MISS','SQ_LDS_BANK_CONFLICT','SQ_INSTS_VMEM_RD','TCC_EA_RDREQ','TCC_EA_RDREQ_32B','TCC_EA1_RDREQ','TCC_EA1_RDREQ_32B','read_bytes','counter_us','read_GBps','cold_pair_us','effective_GBps','nsamples']
w=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n');w.writerow(fields)
for run in sys.argv[1:]:
 d=base/'results'/run
 assert d.exists(),str(d)
 for loc in sorted(d.iterdir()):
  if not loc.is_dir():continue
  t,s=loc.name.split('-')[:2]
  bank,ea=[get(next((loc/p).glob('*counter_collection.csv'))) for p in ('bank','ea')]
  assert bank.keys()==ea.keys(),(run,t,s,bank.keys(),ea.keys())
  for k in sorted(bank):
   assert len(bank[k])==len(ea[k])==3,(k,t,s,len(bank[k]),len(ea[k]))
   def ctr(z,c):return median(x[c]for x in z[k])
   assert ctr(bank,'SQ_WAVES')==ctr(ea,'SQ_WAVES')
   def rd(r):
    n=r['TCC_EA_RDREQ']+r['TCC_EA1_RDREQ']
    half=r['TCC_EA_RDREQ_32B']+r['TCC_EA1_RDREQ_32B']
    assert 0<=half<=n
    return 64*n-32*half
   rate=median(rd(r)/r['ns'] for r in ea[k])
   us,weights=cold.get((t,s,k),(0,0))
   w.writerow([run,t,s,k,*(ctr(bank,c)for c in fields[4:9]),*(ctr(ea,c)for c in fields[9:13]),median(rd(r)for r in ea[k]),round(ctr(ea,'ns')/1000,3),round(rate,3),us or '-',round(weights/us/1e3,3)if us else '-',3])
