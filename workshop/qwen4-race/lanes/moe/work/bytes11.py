# Measured plans, derived traffic. Per-layer means use actual task counts, weights use packed dimensions.
from pathlib import Path
from collections import Counter,OrderedDict,defaultdict
from statistics import mean,correlation
import sys
lines=Path(sys.argv[1]).read_text().splitlines();D=defaultdict(list)
for line in lines:
 if not line.startswith('MOE_TRACE '):continue
 _,a,m,l,i,n,data=line.split();a,m,l,i,n=map(int,(a,m,l,i,n));assert len(data)==22*n
 ds=[int(data[j:j+4],16) for j in range(0,n*22,22)]
 D[a,m,l].append(ds)
for m in [30,16]:
 for arm in [0,1]:
  times={}
  for line in Path(f'plans11/timing{arm}.{m}.tsv').read_text().splitlines():
   l,k,u0,u1,u2=line.split();times[int(l),k]=float(u1)
  for side in ['up','dn']:
   data=defaultdict(list)
   for l in range(40):
    if side=='up': fmt=4 if l<24 else 5;name=('pair16_up' if arm else 'stream_up')+str(fmt);mult=2
    else: fmt=5 if l<16 else 6;name='stride_dn5' if fmt==5 else 'stream_dn6';mult=1
    weight=(fmt*4+4)*mult*192*64;shared=34*mult*192*64
    avg=[]
    for ds in D[arm,m,l]:
     nr=ds.count(65535); n=len(ds)-nr; unique=len(set(ds))-1
     lru=OrderedDict();b=0
     for e in ds:
      if e in lru:lru.move_to_end(e);continue
      size=weight if e<256 else shared;b+=size;lru[e]=size
      while sum(lru.values())>4194304:lru.popitem(last=False)
     avg.append((unique,n,unique*weight+shared,n*weight+nr*shared,b))
    data[fmt].append([times[l,name]]+[mean(v) for v in zip(*avg)])
   for f,records in data.items():
    t,u,n,one,payload,lru=map(list,zip(*records))
    print(m,arm,side,f,'us %.2f U %.2f T8 %.2f MB unique %.2f request %.2f LRU %.2f req %.0f GB/s R(time,T8) %.3f R(time,U) %.3f'%(mean(t),mean(u),mean(n),mean(one)*1e-6,mean(payload)*1e-6,mean(lru)*1e-6,sum(payload)/sum(t)/1e3,correlation(t,n),correlation(t,u)))
   t,u,n,one,payload,lru=map(list,zip(*(r for rs in data.values() for r in rs)))
   print(m,arm,side,'us %.1f floor(unique/request/LRU) %.1f %.1f %.1f'%(sum(t),sum(one)/842000,sum(payload)/842000,sum(lru)/842000))
