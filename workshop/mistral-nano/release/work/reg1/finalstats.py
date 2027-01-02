exec(open('score.py').read().split('for case,v in list(res.items()):')[0])
import csv,glob
base={}
for line in open('../facts/facts.log'):
 if line.startswith('CASE '):n,k=map(int,line.split()[1:])
 if line.startswith('VJ_M5N_RESULT ')and not k:
  r=json.loads(line.split(' ',1)[1]);base[n,r['id']]=r['ids']
for n in [8,10]:
 for kind in (0,1,2,3,4,5,6,7,11,12,13):
  data=res[n,kind]
  assert len(data)==n
  assert all(r['ids']==base[n,r['id']] for r in data)
  v=[r for r in data]
  yields=sum(len(r['ids'])-1 for r in v)/sum(sum(r['k_hist'])for r in v)
  print(n,kind,'median',round(median(63000/r['decode_ms']for r in v),3),'per chat fixed',round(63000/max(r['decode_ms']for r in v),3),'yield',round(yields,3),'cached',min(r['cached_tokens'] for r in v))
for n in (8,10):
 for kind,m in ((8,n),(9,n*2),(10,n*3)):
  p=[x for x in parts[n,kind]if x[0]=='V'][1:]
  p=[x for x in p if x[1]==m]
  print(n,m,len(p),*[round(mean(x[3][y] for x in p),3) for y in ('dense','MoE','AR','other')],round(mean(x[2] for x in p),3))
print('pmc')
r=defaultdict(list)
for row in csv.DictReader(open(glob.glob('pmc4/*/*counter*')[0])):
 if row['Kernel_Name']=='direct':r[row['Counter_Name']].append((float(row['Counter_Value']),float(row['VGPR_Count']),(int(row['End_Timestamp'])-int(row['Start_Timestamp']))/1e3))
assert all(d[0]==0 and d[1]<=48 for d in r['SQ_LDS_BANK_CONFLICT'])
for m in (8,10,16,20,30):
 i=(m-8)*4
 rows=r['TCC_MISS'][i:i+4]
 print(m,*[median(v)for v in zip(*rows)],'GB/s',round(1376*3072*1.0625/median(v[2] for v in rows)/1000))
