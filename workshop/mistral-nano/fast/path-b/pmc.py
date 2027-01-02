"""Reported PMCs are real medians over 3 dispatches. Timing is profiler-affected."""
from pathlib import Path
import collections,csv,sys
from statistics import median
base=Path(__file__).parent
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
fields=['M','S','case','kernel','SQ_WAVES','TCC_HIT','TCC_MISS','SQ_LDS_BANK_CONFLICT','SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','SQ_INSTS_LDS','GRBM_COUNT','TCC_EA_RDREQ','TCC_EA_RDREQ_32B','TCC_EA1_RDREQ','TCC_EA1_RDREQ_32B','read_bytes','counter_us','read_GBps','ALU/WAVE','LDS/WAVE','VMEM/WAVE','nsamples']
w=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n');w.writerow(fields)
for run in sys.argv[1:]:
 d=base/'results'/run
 assert d.exists(),str(d)
 for loc in sorted(d.iterdir()):
  if not loc.is_dir():continue
  t,s=loc.name.split('-')[:2]
  bank,ea,alu=[get(next((loc/p).glob('*counter_collection.csv'))) for p in ('bank','ea','alu')]
  assert bank.keys()==ea.keys()==alu.keys(),(run,t,s,bank.keys(),ea.keys(),alu.keys())
  assert len(bank)>=2
  for k in sorted(bank):
   assert len(bank[k])==len(ea[k])==len(alu[k])==3,(k,t,s,len(bank[k]),len(ea[k]),len(alu[k]))
   def ctr(z,c):return median(x[c]for x in z[k])
   waves=ctr(bank,'SQ_WAVES')
   assert waves==ctr(ea,'SQ_WAVES')==ctr(alu,'SQ_WAVES')
   def rd(r):
    n=r['TCC_EA_RDREQ']+r['TCC_EA1_RDREQ']
    half=r['TCC_EA_RDREQ_32B']+r['TCC_EA1_RDREQ_32B']
    assert 0<=half<=n
    return 64*n-32*half
   rate=median(rd(r)/r['ns'] for r in ea[k])
   w.writerow([t,s,('gate' if 'open' in loc.name else 'plain'),k,*(ctr(bank,c)for c in fields[4:9]),*(ctr(alu,c) for c in fields[9:12]),*(ctr(ea,c)for c in fields[12:16]),median(rd(r)for r in ea[k]),round(ctr(ea,'ns')/1000,3),round(rate,3),*(round(ctr(alu,c)/waves,1) for c in ('SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_INSTS_VMEM_RD')),3])
