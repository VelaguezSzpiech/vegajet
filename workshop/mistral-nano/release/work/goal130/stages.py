import statistics as st
from collections import defaultdict, Counter
import sys
a=None;vals=defaultdict(list)
for l in open(sys.argv[1]+'.log'):
 p=l.split()
 if not p:continue
 if p[0]=='ARMGO':a=tuple(map(int,p[1:]));ls=[]
 if p[0] in ('CLOCKS','RECALL','TEACH'):a=None
 if not a or a[0]!=250007:continue
 if p[0]=='LANE':ls.append(list(map(int,p[2:])))
 if p[0]=='STEP':
  if int(p[2])==10:
   assert len(ls)==10
   z=(int(p[3]),int(p[4])/10,float(p[5]),float(p[6]),sum(v[3]==2 for v in ls))
   vals[a[1:],int(st.mean(v[1] for v in ls)//32)].append(z)
  ls=[]
for (side,phase),arr in sorted(vals.items()):
 if side[0] in [1,3] and side[1]==2 and side[2]==5:
  m,n,v,d,k=map(st.mean,zip(*arr));print(side[0],phase*32,len(arr),*[round(x,3) for x in (m,n,v,d,k,1000*n/(v+d))],Counter(z[0] for z in arr).most_common(3))
