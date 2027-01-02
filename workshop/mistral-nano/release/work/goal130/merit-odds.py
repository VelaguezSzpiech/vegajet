from collections import defaultdict, Counter
import statistics as st
d=defaultdict(list); rows=defaultdict(list); arm=None
for line in open('merit.log'):
 s=line.split()
 if not s:continue
 if s[0]=='ARMGO':arm=tuple(map(int,[s[2],s[4]]));items=[]
 if s[0]=='CLOCKS':arm=None
 if not arm:continue
 if s[0]=='ODDS':items.append(tuple(map(float,s[2:])))
 if s[0]=='STEP':
  if int(s[2])==10:
   n,t=int(s[3]),int(s[4])
   a,b=float(s[5]),float(s[6])
   rows[arm[0],n].append(a)
   d[arm].append((n,t,a,b,items))
  items=[]
for i in [1,3]:
 print('width / time / observations',i,' '.join('%d:%.2f/%d'%(n,st.median(r),len(r)) for (side,n),r in sorted(rows.items()) if side==i))
for k,vs in d.items():
 total=sum(t for n,t,a,b,it in vs)
 time=sum(a+b for n,t,a,b,it in vs)
 norm=sum(t for n,t,a,b,it in d[k[0],5])/len(d[k[0],5])
 g=sum(a+b for n,t,a,b,it in d[k[0],5])/len(d[k[0],5])-time*norm/total
 obs=[e for n,t,a,b,it in vs for e in it if e[2]==0]
 un=sum(1 for l,run,i,m,p,h in obs if not run)
 uh=sum(h for l,run,i,m,p,h in obs if not run)
 print(k,'rounds',len(vs),'step/normalized delta %.3f %.3f'%(time/len(vs),g),'P1hit %.3f'%(sum(r[5] for r in obs)/len(obs)),'untaken hits %d of %d'%(uh,un),'width',Counter(n for n,t,a,b,it in vs).most_common(4))
