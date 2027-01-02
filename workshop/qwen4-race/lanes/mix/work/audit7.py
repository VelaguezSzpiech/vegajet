# Read-only audit of Table 3. Reproduce the exporter's rank selection from rounded launch times.
from collections import Counter,defaultdict
import csv
segments=defaultdict(list)
with open('/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv') as f:
 for r in csv.DictReader(f):
  if r['context']!='118K' or r['drafts']!='0' or r['chats'] not in ('16','30'):continue
  p=r['part']; g='head' if p in ('mix in, head','head','pick') else 'experts' if p.startswith(('mix in, e','router','experts','exchange, e')) else 'attention'
  segments[int(r['chats']),int(r['layer']),g].append((int(r['card']),p,r['kernel'].removeprefix('vj_q4_'),float(r['us'])))
for m in (30,16):
 before=Counter();after=Counter();shift=Counter()
 for (n,l,g),a in segments.items():
  if n!=m:continue
  times=[sum(u for r,p,k,u in a if r==c and not p.startswith('exchange')) for c in range(3)]
  slow=times.index(max(times))
  for r,p,k,u in a:
   if r!=slow:continue
   corrected=('mix in, '+g if k.startswith('mix_late') else 'router' if k.startswith('mix_four') else p)
   before[p]+=u;after[corrected]+=u
   if corrected!=p:shift[p,corrected,k]+=u
 assert abs(sum(before.values())-sum(after.values()))<.001
 print('M',m,'total us',round(sum(before.values()),2))
 for p in sorted(before.keys()|after.keys()):
  if before[p]!=after[p]:print(p,round(before[p],2),'->',round(after[p],2))
 for k,u in sorted(shift.items()):print(k,round(u,2))
 print('all mixers',round(sum(u for p,u in after.items() if p.startswith('mix in')),2))
