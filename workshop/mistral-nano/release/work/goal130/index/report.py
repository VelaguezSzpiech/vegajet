from pathlib import Path
import sys,re,statistics,collections
f=Path(sys.argv[1] if len(sys.argv)>1 else 'card.log')
data=collections.defaultdict(list)
for s in f.read_text().splitlines():
 if not s.startswith('PASS q'):continue
 a=s.split()
 q,m,n,j=tuple(int(x[a:]) for x,a in zip(a[1:5],[1,1,1,5]))
 p={k:float(v)for k,v in (x.split('=') for x in a[5:])}
 assert p['pairs']==41 and p['indices']==m*2048
 data[q,m,n].append([p[k]for k in ('base_us','test_us','delta_us','p10','p90')])
assert len(data)==12 and all(len(v)==2 for v in data.values()),len(data)
print('M,shards, 4x coarse+4x fine estimated milliseconds from isolated pairs, delta with approximate P10/P90')
for m in (15,20,30):
 for q in (16,32):
  z=[sum(sum(x[i]for x in data[q,m,n])*2e-3 for n in (32768,16384))for i in range(5)]
  print(m,q,*[round(x,4)for x in z])
  for n in (32768,16384):
   print(' ',n,'mean us',*[round(statistics.mean(x[i] for x in data[q,m,n]),2) for i in range(3)])
