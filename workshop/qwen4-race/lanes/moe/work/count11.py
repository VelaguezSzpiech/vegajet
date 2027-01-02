# Four 16-row steps approximate a 64-row step; these are temporal cohorts, not 64 independent chats.
# Compare neighboring and interleaved steps; both run as 2x32, so a hot expert may be read twice even at cap32.
import collections,statistics,sys
from pathlib import Path
D={}; C=collections.Counter
for line in Path(sys.argv[1]).open():
 if not line.startswith('MOE_TRACE 0 '):continue
 _,a,m,l,i,n,data=line.split();m,l,i,n=map(int,(m,l,i,n));e=C()
 for j in range(0,n*22,22):
  x=int(data[j:j+4],16)
  if x!=65535:e[x]+=int(data[j+4:j+6],16)
 assert sum(e.values())==8*m
 D[m,l,i]=e
for m,sep in [(16,0),(30,0),(64,1),(64,10)]:
 R=[];H4=C();H8=C();L=collections.defaultdict(list)
 for l in range(40):
  for i in range(40):
   if sep:
    a,b,c,d=[D[16,l,(i+j*sep)%40] for j in range(4)];chunks=[a+b,c+d]
   else:chunks=[D[m,l,i]]
   allrows=sum(chunks,C());u=len(allrows)
   def reads(k,h):
    rd={e:sum((chunk[e]+k-1)//k for chunk in chunks) for e in allrows};h.update(rd.values());return sum(rd.values())
   t4,t8=reads(4,H4),reads(8,H8)
   W=(2*(20 if l<24 else 24)+(24 if l<16 else 28))*192*64;S=102*192*64
   row=(u,t4,t8,t4*W+((m+3)//4)*S,t8*W+((m+7)//8)*S,u*W+S)
   R.append(row);L[l].append(row)
 means=[statistics.mean(c) for c in zip(*R)]
 print(m,sep,'U T4 T8',*[round(x,3)for x in means[:3]],'read ratios',*[round(x/means[0],3)for x in means[1:3]],'MB 4/8/1',*[round(x*40/1e6,1) for x in means[3:]],'us',*[round(x*40/842000,1) for x in means[3:]])
 print('T4 multiplicity',sorted(H4.items()),'T8',sorted(H8.items()))
 with open(f'plans11/counts{m}.{sep}.tsv','w') as f:
  print('layer','unique','tasks4','tasks8','bytes4','bytes8','bytesOnce',sep='\t',file=f)
  for l in sorted(L):print(l,*[round(statistics.mean(c),3) for c in zip(*L[l])],sep='\t',file=f)
