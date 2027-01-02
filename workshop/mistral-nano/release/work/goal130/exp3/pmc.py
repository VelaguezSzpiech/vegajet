from collections import Counter, defaultdict
import csv,statistics,struct
from pathlib import Path
archive=Path(__file__).resolve().parents[2]/'ten100.xSt4H2'
samples=[]
with open(archive/'blk10.bin','rb') as f:
 while w:=f.read(4):
  m=int.from_bytes(w,'little');t=4 if m<=17 else 8
  counts=Counter(struct.unpack(f'{m*10}I',f.read(m*40)));assert len(f.read(m*864))==m*864
  groups=[min(t,v-j) for v in counts.values() for j in range(0,v,t)]
  cap=sum(j if j<=2 else 4 if j<=4 else 8 for j in groups)
  samples.append((m,len(counts),len(groups),cap)) 
g=defaultdict(list);k=-1
for r in csv.DictReader(open(next((archive/'expm1').glob('*/*counter*.csv')))):
 if r['Kernel_Id']=='1' and r['Counter_Name']=='SQ_INSTS_VALU': k+=1
 if r['Kernel_Id'] not in ('8','10','14','15'):continue
 key=k//2,int(r['Kernel_Id'] in ('10','15'));g[key,r['Counter_Name']].append(float(r['Counter_Value']));g[key,'us'].append((int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e3)
print('m uniq groups cap side us MissMB HitMB UniqueMB GroupMB GB/s MVALU LDSconf Waves')
for i,(m,u,n,cap) in enumerate(samples):
 for side in range(2):
  us,miss,hit,alu,lds,waves=[statistics.median(g[(i,side),s]) for s in ('us','TCC_MISS','TCC_HIT','SQ_INSTS_VALU','SQ_LDS_BANK_CONFLICT','SQ_WAVES')]
  assert lds==cap*(30 if side else 132)
  assert waves==(48 if side else 88)*m*10
  print(m,u,n,cap,side,*[round(x,2)for x in [us,miss*64e-6,hit*64e-6,u*.561408,n*.561408,miss*64e-3/us,alu*1e-6,lds,waves]])
