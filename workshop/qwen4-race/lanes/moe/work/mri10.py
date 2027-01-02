# Table 4 timing by segment, fitted to the plain step following mri/export.py
import collections, re, json
from pathlib import Path
lines=Path('/srv/dev/projects/qwen4-race/swarm/log/table4.log').read_text().splitlines()
for m in [30,16]:
 plain=1000*float(next(re.search(r'cards ([.0-9]+)',l)[1] for l in lines if l.startswith(f'STEP chats={m} ') and 'profiled' not in l))
 rows=[];sim={}
 for fmt in [4,5]:
  p=Path(f'stream{m}.{fmt}');assert json.loads(Path(str(p)+'.json').read_text())['model']=='d6476e8ccf61'
  for l in p.read_text().splitlines():
   if l.startswith('vj_q4_'):sim[l.split()[0][6:]]=float(l.split()[3])
 for l in lines:
  if not l.startswith('MRI ') or not l.endswith(f'case={m}x1'):continue
  kv=dict(s.split('=',1) for s in l.split()[1:]);stage,k=kv['part'].split(':'); k=k[6:]
  seg='moe' if stage in ('moe','site_moe') else 'head' if stage=='head' else 'attn'
  rows.append((int(kv['layer']),seg,k,int(kv['card']),float(kv['us']),float(kv['launches']),stage.startswith('site_')))
 def build(stamp):
  work=collections.defaultdict(lambda:[0.,0.,0.]);part=collections.defaultdict(lambda:[0.,0.,0.]);card=collections.defaultdict(lambda:[0.,0.,0.]);critical=collections.Counter();cnt=collections.Counter()
  for l,s,k,c,t,n,ar in rows:
   t=max(0,t-n*stamp);part[l,s,k][c]+=t;card[k][c]+=t
   if not ar:work[l,s][c]+=t
   if c==1:cnt[k]+=n
  for (l,s,k),v in part.items():critical[k]+=v[work[l,s].index(max(work[l,s]))]
  moe=collections.Counter()
  for (l,s,k),v in part.items():
   if s=='moe':moe[k]+=v[work[l,s].index(max(work[l,s]))]
  return sum(critical.values()),card,critical,work,cnt,moe
 lo,hi=-1,6
 for _ in range(20):
  x=(lo+hi)/2
  if build(x)[0]>plain:lo=x
  else:hi=x
 total,card,crit,w,n,moe=build(lo)
 print(m,'MEASURED plain',plain,'fitted',round(total,1),'stamp us',round(lo,3),'critical MoE layers per rank',collections.Counter(v.index(max(v))for (l,s),v in w.items()if s=='moe'))
 for k in sorted(card.keys()&sim.keys()):
  a=card[k][1];b=sim[k]*n[k];print(k,'MEASURED net',*(round(x,1)for x in card[k]),'critical %.1f FORECAST %.1f delta %+.1f (%+.1f%%)'%(crit[k],b,b-a,100*(b-a)/a))
 for label,pat in [('mix','hc_|mix_late'),('router','mix_four|router|plan'),('expert up + quant','stream_up|moe8_quant'),('down + reduce','_dn|reduce')]:
  print(label,round(sum(v for k,v in moe.items() if re.search(pat,k)),1),{k:round(v,1) for k,v in moe.items() if re.search(pat,k)})
 print('MoE segment times us per card excl exchange',*[round(sum(v[c] for (l,s),v in w.items() if s=='moe'),1) for c in range(3)])
