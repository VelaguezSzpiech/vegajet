"""Optimistic full duplex fluid model. Time origin = last arrival at the site.
Arrival skew from trace8 prior half. Two x16 cards 0,2 and one x8 card 1.
Each transaction consumes one endpoint on sender and receiver. A direct
wave of columns needs two x8 transfers per direction, a relayed one one.
We give each x16 link *independent* service for 0<->2 traffic (optimistic).
Compare late and early hubs under the same assumptions, not a card forecast.
"""
import collections,re,sys,statistics
from itertools import product
trace=collections.defaultdict(dict)
for line in open(sys.argv[1]):
 if not line.startswith('MRI layer='): continue
 m=re.fullmatch(r'MRI layer=(-?\d+) part=(.*?) card=(\d+) us=(\S+) launches=(\d+)\n?',line)
 l,p,c,t,n=m.groups();trace[int(l),p][int(c)]=float(t)
sites=[]
for l in range(42):
 for which,parts in [('ffn',['q_a+kv_a','q_a+kv_a+index_k','q_b+k_b+norm','attend+gate','attend+gate+index_store','values','out']),('attn',['ffn_out','expert_down','expert_gate/up'])]:
  if which=='attn' and (not l or l==41 or l+1 in [1,11,21,31]): continue
  times=[sum(trace[l,p].get(c,0) for p in parts) for c in range(3)]
  sites.append((l,which,tuple(x-max(times) for x in times)))
assert len(sites)==79
# Per wave payload 13 lines of 64 B. Hubs in units of two waves.
b=832/6850; f=832/12980; H=.8

def end(start,L,ha,hb):
 direct=16-ha-hb;src,dst=start[0],start[2];slow=start[1]
 # fast to fast: send all non-hub data first, relay inputs before direct
 into=[src]*direct+[dst]*direct;wire=[src+(16-ha)*f,dst+(16-hb)*f]; t=slow
 # slow to both: priority for relayed waves, choose later arrival as hub first
 for hub,n in sorted([(0,ha),(1,hb)],key=lambda p:-start[2*p[0]]):
  for i in range(n):
   t+=b;ready=max(start[hub*2],t+L,start[2-2*hub]+(i+1)*f+L)+H
   into.append(ready);wire[hub]=max(wire[hub],ready)+f
 slow_end=t+2*direct*b
 q=-100
 for r in sorted(into):q=max(q,r)+b
 return max(q,slow_end,*wire)+L
for which in ('ffn','attn'):
 arrivals=[a for l,w,a in sites if w==which]; print(which,len(arrivals),'mean offsets',*[round(statistics.mean(v),3) for v in zip(*arrivals)])
 cmd=[(a,b) for a,b in product(range(0,17,2),repeat=2) if a+b<=16]
 for L in (1.1,1.4,1.66,2.):
  saved={k:[end(s,L,2,2)-end(s,L,*k) for s in arrivals] for k in cmd};best=max(cmd,key=lambda k:sum(saved[k]));
  print('trip',L,'best hubs',best,'saved %.2f oracle %.2f direct %.2f'%(sum(saved[best]),sum(map(max,zip(*saved.values()))),sum(saved[0,0])))
