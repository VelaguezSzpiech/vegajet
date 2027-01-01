"""Archived CPU calculation, no device queries. Run python3 -B budget.py."""
import sys,re
from pathlib import Path
from collections import Counter
import numpy as np
base=Path(__file__).resolve().parent
W=base.parent
sys.path.insert(0,str(W/'expert'))
from grid import route_data
log=(W/'sparse7.log').read_text().splitlines()
sets={}; arm=''
for l in log:
 if l.startswith('ARMGO '):arm=l.strip();sets.setdefault(arm,Counter())
 if arm and l.startswith('STEP ') and l.split()[2]=='10':sets[arm][int(l.split()[3])]+=1
print('sparse7 FP16 fully active round weights')
for arm,c in sets.items():
 if arm.startswith('ARMGO 250007 1 '):print(arm,sorted(c.items()),sum(c.values()),'M15,20 share',(c[15]+c[20])/sum(c.values()))
paths=[]
for l in log:
 if l.startswith('path rank 1:'):paths.append({})
 if l.startswith('path rank 1 '):
  p=l.split()
  paths[-1][p[3]]=(int(p[4])/12,float(p[8]))
q=[p for p in paths if 'vj_m5n_packed_score/2560' in p and 'vj_m5n_full_chunk/320' in p][0]
print('sparse7 FP16 M20 rank 1, packed_score and full_chunk')
for key in ('vj_m5n_full_chunk/320','vj_m5n_packed_score/5120','vj_m5n_compact_down/620','vj_m5n_compact_up/4400','vj_m5n_row_mix/20','tile2d/192','norm64/20','collapse/120','ep/120','collapse/240','collapse/40'):
 print(key,q[key])
def us(key):return q[key][1]
up=us('vj_m5n_compact_up/4400');down=us('vj_m5n_compact_down/620')
print('Latency scenarios, ms/step')
print('All 28 up ep removed',28*us('ep/120')*.001)
print('Both shared collapse + ep',28*(us('collapse/120')+us('ep/120'))*.001)
print('All 32 GDP norm',32*us('norm64/20')*.001)
print('One max additional small 4.33us overlap per expert layer',28*us('collapse/240')*.001)
print('Hide all 8 attn expert up behind separate work (ignoring contention and existing prep overlap)',8*up*.001)
print('Hide GDP O tile2d under up instead of collapse (aggregate mean as proxy)',20*(us('tile2d/192')-us('collapse/240'))*.001)
print('Hide GDP norm under up instead of collapse (aggregate mean as proxy)',20*(us('norm64/20')-us('collapse/240'))*.001)
print('Attn hide both experts before separate row_mix, optimistic',8*(up+down-us('vj_m5n_row_mix/20'))*.001)
for m in (15,20):
 data=route_data(m)
 des=np.array([int(t) for l in open(W/'step0.log') if l.startswith(f'EXPERT {m} ') for t in l.split()[2:]])
 uq=np.unique([u for u,n in data]); nearest=uq[np.abs(uq[:,None]-des).argmin(axis=0)]
 counts=Counter(u for u,n in data)
 weight=np.array([np.sum(nearest==u)/counts[u] for u,n in data])
 out=[]
 for uniq,n in data:
  pad=sum(t+(t%2 if t>1 else 0)for t in n)
  cap=sum(t if t<=2 else 4 if t<=4 else 8 for t in n)
  out.append([uniq,len(n),pad,cap,*[n.count(t) for t in range(1,9)]])
 v=np.average(np.array(out),weights=weight,axis=0);u,g,p,c=v[:4]
 def emit(label,*x):print(label,*np.round(x,4))
 print('M',m,'archive',len(data),'step0',len(des))
 emit('target mean, matching MAE',des.mean(),np.abs(nearest-des).mean())
 emit('matched unique, groups, dot slots, load slots, groups by 1..8',*v)
 emit('up WGs, down WGs active (extra down rows), idle WG pct',g*22,g*3,m,100*(1-g/(10*m)))
 emit('up waves, down waves active (extra down rows); idle up/down waves',g*88,g*48,m*16,(m*10-g)*88,(m*10-g)*48)
 emit('live barrier groups up 3, down 1; wg-wave arrivals',g*22*3,g*3,3*g*88+g*48)
 emit('if 1GHz, 60 CU, all arrivals at 4 cycles each, ms',28*(3*g*88+g*48)*4/60e6)
 emit('barrier wave arrival cycles needed at 1GHz 60CU to reach .5ms',.5*60e6/28/(3*g*88+g*48),.5*60e6/28/(g*88))
 emit('staging excess loads MB step, total MB step, intermediate write MB step',28*(c-10*m)*(22*864+3*1548)*1e-6,28*c*(22*864+3*1548)*1e-6,28*10*m*(1548+768*4)*1e-6)
 emit('staging excess ms, all staging ms @ 425 GB/s, all staging ms @ 842 GB/s',28*(c-10*m)*(22*864+3*1548)/425e6,28*c*(22*864+3*1548)/425e6,28*c*(22*864+3*1548)/842e6)
 emit('LDS conflict events, cost if 1 GHz, 60 CU, 1 cycle/event ms',c*(132+30),28*c*(132+30)/60e6)
 emit('unique weights MB layer both directions, duplicates MB step max',2*u*.561408,28*(g-u)*1.122816)
from grid import ff
mixer="GGGAGGGAGGGGAGGGGAGGGGAGGGGAGGGGAGGGAGGG"
assert len(ff)==len(mixer)==40
att=np.array([mix=='A'for f,mix in zip(ff,mixer) if f=='E'])
assert att.sum()==8
print('Step 0 exact uncached one-pass compulsory distinct expert weight traffic per rank, MB/layer')
for m in (15,20):
 a=np.array([[int(t)for t in l.split()[2:]]for l in open(W/'step0.log') if l.startswith(f'EXPERT {m} ')])
 for which,mask in [('att',att),('gdp',~att)]:
  s=a[:,mask]
  print(m,which,s.shape,'mean unique',round(s.mean(),2),'mean up+down bytes',round(1.122816*s.mean(),3),'us at 1167.36 GB/s',round(1.122816*s.mean()*1000/1167.36,3))

print('Two-dispatch overlap what-if, direct projections assume zero HBM/CU contention.')
weight=sets['ARMGO 250007 1 2 5']
v=[]
for m,u,d,r,solo in [(15,(up+34.45)/2,(down+39.15)/2,(us('vj_m5n_row_mix/20')+31.32)/2,55.36),(20,up,down,us('vj_m5n_row_mix/20'),(55.2+66.08)/2)]:
 # Four scored layers have two independent long stages for up and down.
 score=u+d-r
 # Other four have only one such long stage, so leave down fused when faster.
 one=max(u, score-max(0,solo-us('tile2d/192')))
 print(m,'us up/down+mix/row/solo/score/one',*np.round([u,d,r,solo,score,one],3))
 v.append([u*8e-3,(one+score)*4e-3,(score+u+us('tile2d/192'))*4e-3])
print('All up hidden, both dispatches on scored, free split on unscored',np.round(v,4))
print('Weighted M15,M20 only',np.round(np.average(v,axis=0,weights=[weight[15],weight[20]]),4))
