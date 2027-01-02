"""Sensitivity by starting width with observed W7 phase costs."""
from replay import *
import statistics as st
def widths(name):
 r=defaultdict(list);k=None
 for line in open(W/name):
  if line.startswith('ARMGO '):k=tuple(map(int,line.split()[1:]))
  if line.startswith('RECALL'):k=None
  if k and k[0]==250007 and k[1] in (1,3) and line.startswith('STEP '):
   _,roundid,a,m,y,v,*_=line.split()
   if int(a)==10:r[k[1],int(m),int(roundid)>38].append(float(v))
 return r
def table(result):
 a=widths('sparse7.log');p=widths('merit.log')
 for side in [1,3]:
  print('W7 phase medians side',side,'columns M, early count/median, late count/median')
  for m in range(15,31):
   if (side,m,False) in a or (side,m,True) in a:print(m,*[(len(a[side,m,x]),round(st.median(a[side,m,x]),3))if a[side,m,x]else ()for x in [False,True]])
 for key,rows in sorted(result.items()):
  s=key[0];print('ARM',key)
  k=2048,'L4';g=defaultdict(Counter)
  for m,y,v,d,miss,choices in rows:
   b=sum(k in c for c in choices);h=sum(c.get(k,0)for c in choices)
   g[m][b,h]+=1
  for m in sorted(g):print('m',m,'transitions (added rows,hits) x count',sorted(g[m].items()))
  t=sum(v+d for _,_,v,d,*_ in rows);total_y=sum(y for _,y,*_ in rows);n=len(rows)
  q=result[s,2,5];ref=sum(v+d for m,y,v,d,*_ in q)/sum(y for m,y,*_ in q)
  def gain(h,c):return (ref-(t+c)/(total_y+h))*sum(y for m,y,*_ in q)/len(q)
  u=sum(b*c for x in g.values()for (b,h),c in x.items());h=sum(h*c for x in g.values()for (b,h),c in x.items())
  print('constant cost per added row, ms: modeled gain vs policy5 ms/round')
  print([(c,round(gain(h,c*u),4)) for c in [0,.25,.4,.45,.5,.55,.6,.7,.8]])
  print('break-even cost against policy5 at .5 ms/round', (gain(h,0)-.5)/(gain(h,0)-gain(h,u)))
  print('K1 opportunity real timing model comparison')
  for phase in ['W7 linear through M15/20/24/30 using early medians','W7 with W6 inferred M16-19 tile offsets','W7 charged only to M20+ bands']:
   c=h=u=0
   for m,y,v,d,miss,choices in rows:
    b=sum(k in z for z in choices);plus=sum(z.get(k,0)for z in choices)
    if not b or (phase.startswith('W7 charged') and m<20):continue
    nodes={i:st.median(a[s,i,False]) for i in (15,20,24,30) if a[s,i,False]}
    if phase.startswith('W7 with'):
     for i in (16,17,18,19):
      if p[s,i,True] and p[s,20,True]:
       ratio=(st.median(p[s,i,True])-st.median(p[s,15,True]))/(st.median(p[s,20,True])-st.median(p[s,15,True]))
       nodes[i]=nodes[15]+(nodes[20]-nodes[15])*ratio
    xp=sorted(nodes);ys=[nodes[i] for i in xp]
    c+=np.interp(m+b,xp,ys)-np.interp(m,xp,ys);h+=plus;u+=b
   print(phase,'hits/offers ms_per_row net',h,u,round(c/max(1,u),4),round(gain(h,c),4))
if __name__=='__main__':table(metrics())
