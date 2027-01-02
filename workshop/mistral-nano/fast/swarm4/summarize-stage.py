"""Audit the recorded stage decision without writing to the archive or resubmitting."""
from pathlib import Path
import statistics as s,json
def load(a):return json.loads(Path(a+'.json').read_bytes())
turns=load('turns');pk=load('health');p=load('promotion');q=load('quality');z=load('parity')
gold=load('golden-identical')
assert len(turns)==173 and all(gold.values()) and all(q[a]['reproduces']for a in ('base','turbo0'))
assert all(not p[a]['eligible']for a in ('q8','turbo','max'))
assert pk['ok'] and max(t['pause']for t in turns)==0
for a in ('q8','turbo','max'):
 print(a,q[a]['hits'],q[a]['kl'],z['exact'][a],z['checked'][a])
 assert z['exact'][a]==z['checked'][a]
 for i in [8,10]:
  for scale in [0,.85]:
   d=[r for r in turns if r['op']=='recall'and r['k'] and r['arm']==a and r['c']==i and r['scale']==scale]
   assert len(d)==1 and sum(sum(x['recall']) for x in d[0]['responses'])==3*i and all(x['facts_exact']for x in d[0]['responses'])
print('health',pk)
levels={'Golden Q8':'base','Golden Turbo':'turbo0','Staged Q8':'q8','Staged Turbo':'turbo','Staged Turbo-Max':'max'}
lines=Path('/srv/dev/projects/m5n-fast/tools/m5n/SWARM_STAGE.md').read_text().splitlines()
for name,a in levels.items():
 row=next(l for l in lines if l.startswith(name+' | '))
 vals=[x.strip()for x in row.split('|')]
 for i,j in [(8,2),(10,3)]:
  data={t['label']:t for t in turns if t['op']=='direct' and t['k'] and t['arm']==a and t['c']==i and t['prefix']==249984}
  assert len(data)==3 and all(t['all256']for t in data.values())
  ts=[data[k]for k in ('prose','code','edit')]
  assert vals[j]==' / '.join(f"{r['vtps']:.1f}" for r in ts),(a,i,vals[j])
  print(name,i,' '.join(' / '.join(f'{r[k]:.3f}'for r in ts)for k in ['vtps','min','tp_round','draft','host']))
print('Short native outputs',[(t['i'],t['arm'],r['id'],r['tokens'])for t in turns if t['op']=='native'for r in t['responses']if r['tokens']!=256])
print('All recorded measurements agree')
