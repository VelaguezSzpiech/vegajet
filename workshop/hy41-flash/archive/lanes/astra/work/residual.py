"""Assess raw down gap by actual fixed rank, corrected stamp, not per-layer maxima."""
import collections,statistics,pathlib,re
K=pathlib.Path('../../draft2/work/cards'); raw=collections.defaultdict(list)
for row in open(K/'trace8.log'):
 if row.startswith('MRI layer=') and 'part=expert_' in row:
  x=dict(kv.split('=') for kv in row.split()[1:]);l=int(x['layer']);c=int(x['card']);t=float(x['us'])-1.5*int(x['launches']);f=18 if l<=7 else 21 if l<=18 else 23
  raw[c,x['part'],f].append(t)
for c in range(3):
 sums=[]
 for p in ['expert_gate/up','expert_down']:
  a=[raw[c,p,f] for f in [18,21,23]]; assert list(map(len,a))==[7,11,23];sums.append(sum(map(sum,a)));print(c,p,round(sums[-1],2),'mean/stdev by down fmt',[(round(statistics.mean(v),3),round(statistics.stdev(v),3)) for v in a])
 print('total',round(sum(sums),2))
base={};corr={}
for row in open('down.log'):
 if ' base us ' in row:base[int(row.split()[3])]=float(row.split()[6])
for row in open('winner.log'):
 if row.startswith('base '):corr[int(row.split()[1])]=float(re.search('correction (\\S+)',row)[1])
for c in range(3):
 print('rank',c,'net excess vs layer sample',sum(sum(t-base[f] for t in raw[c,'expert_down',f]) for f in base),'winner attribution',sum(corr[f]*len(raw[c,'expert_down',f]) for f in base))
