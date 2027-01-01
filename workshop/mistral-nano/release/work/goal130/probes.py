from collections import defaultdict, Counter
import statistics as st
d=defaultdict(list); arm=None
for line in open('merit.log'):
 s=line.split()
 if not s:continue
 if s[0]=='ARMGO':arm=tuple(map(int,[s[2],s[4]]));items=[];ls=[]
 if s[0]=='CLOCKS':arm=None
 if not arm:continue
 if s[0]=='ODDS':items.append(tuple(map(float,s[2:])))
 if s[0]=='LANE':ls.append(int(s[3]))
 if s[0]=='STEP':
  if int(s[2])==10:
   n,t=int(s[3]),int(s[4])
   a,b=float(s[5]),float(s[6])
   d[arm[0],int(st.mean(ls)//64)].append((n,t,a,b,items))
  items=[];ls=[]
for k,vs in d.items():
 total=sum(t for n,t,a,b,it in vs)
 time=sum(a+b for n,t,a,b,it in vs)
 obs=[e for n,t,a,b,it in vs for e in it if e[2]==0]
 un=sum(1 for l,run,i,m,p,h in obs if not run)
 uh=sum(h for l,run,i,m,p,h in obs if not run)
 print(k,'rounds',len(vs),'step %.3f yield %.3f missed %.3f P1hit %.3f'%(time/len(vs),total/len(obs),uh/len(obs),sum(r[5] for r in obs)/len(obs)),'untaken hits %d of %d'%(uh,un))
 for w in (10,12,14,15,16,17,18,20,24,30):
  ts=[(a,b,t) for n,t,a,b,it in vs if n==w]
  if len(ts)>=6:print(w,len(ts),*[round(st.mean(x),3) for x in zip(*ts)])
