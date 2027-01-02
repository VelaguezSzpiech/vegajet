# Quantify classification effects with compare.py's slowest-part convention.
import re,collections,sys
from pathlib import Path
D=Path('/srv/dev/projects/qwen4-race/swarm')
src=(D/'mri/export.py').read_text(); ns={'re':re,'sys':sys};exec(src[src.index('def part(st,k):'):src.index('GROUP={')],ns);part=ns['part']
lines=(D/'log/table2.log').read_text().splitlines()
for m in [30,16]:
 plain=1000*float(next(re.search(r': ([.0-9]+) ms',l)[1] for l in lines if l.startswith(f'STEP chats={m} ') and 'profiled' not in l))
 rows=[]
 for l in lines:
  if not l.startswith('MRI ') or not l.endswith(f'case={m}x1'):continue
  kv=dict(s.split('=',1) for s in l.split()[1:]);stage,k=kv['part'].split(':');rows.append((int(kv['layer']),stage,k,int(kv['card']),float(kv['us']),float(kv['launches'])))
 full={l for l,s,*_ in rows if s=='full'}
 for fix in range(3):
  d=collections.defaultdict(lambda:[0.,0.])
  for l,s,k,c,t,n in rows:
   p=part(s,k)
   if fix and 'vj_q4_mix_late' in k:p='mix in, experts' if s=='moe' else 'mix in, attention' if s in ('linear','full') else 'mix in, head'
   if fix==2 and p is None:p='full out' if l in full else 'linear out'
   if p is None:continue
   d[l,p,c][0]+=t;d[l,p,c][1]+=n
  best={}
  for (l,p,c),v in d.items():
   if (l,p) not in best or v[0]>best[l,p][0]:best[l,p]=v
  count=sum(v[1] for v in best.values());stamp=(sum(v[0] for v in best.values())-plain)/count
  g=collections.Counter()
  for (_,p),(v,n) in best.items():g[p]+=v-n*stamp
  print(m,['current','fix mix','fix mix + out'][fix],'n',count,'stamp',round(stamp,3),'step',round(sum(g.values())),{p:round(g[p]) for p in ['experts up','experts down','mix in, experts','mix in, attention','linear in','full in','linear out','full out']})
