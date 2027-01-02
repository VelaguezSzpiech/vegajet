from collections import Counter,defaultdict
import math,statistics as st
d=defaultdict(Counter)
arm=items=None
for line in open('merit.log'):
 s=line.split()
 if not s:continue
 if s[0]=='ARMGO':
  arm=int(s[2]),int(s[4]);items=[];ls=[];prev=[0.0]*10;seen=[0.0]*10
 if s[0]=='CLOCKS':arm=None
 if not arm:continue
 if s[0]=='ODDS' and s[4]=='0':items.append((int(s[2]),int(s[3]),float(s[5]),float(s[6]),int(s[7])))
 if s[0]=='LANE':ls.append(int(s[3]))
 if s[0]=='STEP':
  if int(s[2])==10 and len(items)==10 and int(s[3])<=20:
   selected=sum(int(q[1]>0) for q in items);late=st.mean(ls)>64
   hist=d[arm[0],late]
   hist.update(all=1,selected=selected,taken=sum(q[4] for q in items if q[1]),oracle=min(selected,sum(q[4] for q in items)))
   for i,fun in enumerate([lambda q:q[2],lambda q:q[3],lambda q:q[3]+.025*min(q[2],6),lambda q:q[3]+.08*prev[q[0]]/(1+seen[q[0]]),lambda q:q[2]+2*prev[q[0]]/(1+seen[q[0]])]):
    hist[i]+=sum(q[4] for q in sorted(items,key=fun,reverse=True)[:selected])
   for l,k,m,p,h in items:prev[l]=.85*prev[l]+h-p;seen[l]=.85*seen[l]+1
  items=[];ls=[]
for k,v in d.items():
 print(k,v['all'],round(v['taken']/v['all'],3),{i:round((v[i]-v['taken'])/v['all'],4) for i in [0,1,2,3,4,'oracle']})
