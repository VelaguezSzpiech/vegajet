# Read only task IDs and slot assignments. No prompts, states, logits or weights in capture.
from pathlib import Path
from collections import Counter,defaultdict,OrderedDict
import sys,struct,statistics,math
path=Path(sys.argv[1]);out=Path(sys.argv[2]) if len(sys.argv)>2 else None
if out:out.mkdir(exist_ok=True)
D={};T={};P={}
for line in path.open():
 if not line.startswith('MOE_TRACE '):continue
 _,a,m,l,i,n,data=line.split();a,m,l,i,n=map(int,(a,m,l,i,n));key=(a,m,l,i)
 assert a in [0,1] and m in [16,30] and 0<=l<40 and 0<=i<40 and 0<n<=8*m+(m+7)//8
 assert key not in D and len(data)==22*n,(key,n,len(data))
 picks=[None]*(9*m); desc=[]; raw=bytearray()
 for b in range(0,n*22,22):
  e,c,lo,hi=[int(data[b+j:b+k],16) for j,k in [(0,4),(4,6),(6,14),(14,22)]]
  assert (e==65535 or e<256) and 1<=c<=8
  raw+=struct.pack('<4I',e,c,lo,hi);desc.append((e,c));pack=lo+(hi<<32)
  for j in range(c):
   p=(pack>>(8*j))&255;row=p>>3;slot=8 if e==65535 else p&7;pos=row*9+slot
   assert row<m and picks[pos] is None,(key,e,p,row,slot)
   picks[pos]=e
 assert all(len(set(picks[j*9:j*9+9]))==9 for j in range(m)) and None not in picks
 cnt=Counter(picks);assert sum((x+7)//8 for x in cnt.values())==n
 D[key]=desc;T[key]=tuple(picks);P[key]=raw
print('verified records',len(D));assert D
mean=statistics.mean
for m in [30,16]:
 keys=[(l,i) for a,b,l,i in D if not a and b==m];same=[(l,i) for l,i in keys if T[0,m,l,i]==T.get((1,m,l,i))]
 print('rows',m,'base',len(keys),'paired',sum(a==1 and b==m for a,b,l,i in D),'same row assignments',len(same))
 stats=[];samples=defaultdict(list)
 for l,i in keys:
  ds=D[0,m,l,i];c=Counter(T[0,m,l,i]);del c[65535]; u=len(c);t4=sum((v+3)//4 for v in c.values());t8=sum((v+7)//8 for v in c.values());t16=sum((v+15)//16 for v in c.values())
  B=192*2048//32;up=(40 if l<24 else 48)*B;dn=(24 if l<16 else 28)*B;sh=102*B
  def mb(tasks,k):return (tasks*(up+dn)+(1 if k==1 else (m+k-1)//k)*sh)*1e-6
  row=[u,t4,t8,t16,mb(t4,4),mb(t8,8),mb(t16,16),mb(u,1),*[(list(c.values())).count(k) for k in [1,2]]]
  stats.append(row)
  if (l,i) in same:samples[l].append((i,t8,u,max(c.values())))
 avg=[mean(xs) for xs in zip(*stats)];print('mean U/T4/T8/T16',*(round(x,3) for x in avg[:4]),'mean hit multiplicity/T8',round(avg[2]/avg[0],3))
 print('DERIVED MB/step 4/8/16/once',*(round(x*40,1) for x in avg[4:8]),'us/step',*(round(x*40/.842,1) for x in avg[4:8]),'single/pair',*avg[-2:])
 for a in [0,1]:
  reuses=[];miss=[];first=[];last=[];peak=[];hist=Counter()
  for l,i in same:
   ds=D[a,m,l,i];seen={};cost=[];cache=OrderedDict();traffic=0
   for j,(e,c) in enumerate(ds):
    if e in seen:reuses.append(j-seen[e]);
    seen[e]=j;hist[c]+=1
    weight=(68 if e==65535 else 40 if l<24 else 48)*192*64
    if e in cache:cache.move_to_end(e)
    else:
     cache[e]=weight;traffic+=weight
     while sum(cache.values())>4194304:cache.popitem(last=False)
   miss.append(traffic/1e6);first.append(sum(c for e,c in ds[:8]));last.append(sum(c for e,c in ds[-8:]));peak.append(max(sum(c for e,c in ds[j::2*m]) for j in range(2*m)))
  print('mode',a,'tasks by size',sorted(hist.items()),'avg reuse distance',round(mean(reuses),2),'adjacent fraction',round(reuses.count(1)/len(reuses),3),'ideal LRU 4MB up MB/step',round(mean(miss)*40,1),'load first8/last8/peak',*(round(mean(z),2)for z in [first,last,peak]))
 if not out:continue
 with (out/f'cases{m}.txt').open('w') as f:
  for lo,hi in [(0,16),(16,24),(24,40)]:
   num=hi-lo; pool=[(l,*sample) for l in range(lo,hi) for sample in samples[l]];pool.sort(key=lambda x:x[2]);assert pool
   for part in [pool[:len(pool)//2],pool[len(pool)//2:]]:
    mu=[mean(v) for v in zip(*part)]
    l,i,t8,u,mx=min(part,key=lambda x:sum((x[k]-mu[k])**2 for k in range(2,5)))
    print(m,l,i,num//2,t8,u,mx,file=f)
    with (out/f'plan{m}.{l}.{i}').open('wb') as g:
     for a in (0,1):g.write(struct.pack('<I',len(D[a,m,l,i]))+P[a,m,l,i])
