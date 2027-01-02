from pathlib import Path
import collections,json,hashlib,sys,re
b=Path(__file__).absolute().parent.parent;w=b/'path-b'
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse
for o,x in json.loads((w/'selection.json').read_text()).items():
 for a in ('q8','turbo'):
  assert hashlib.sha256((w/a/o).read_bytes()).hexdigest()==x['sha']
 if 'fold' not in o:continue
 for name in ['cpu','card']:
  f,s,n=x['checks'][name]
  lines=[l for l in (w/f).read_text().splitlines() if l.startswith(s)]
  assert len(lines)>=n and all('CPU/stock/fold+guards exact' in l for l in lines)
  if name=='card':
   assert all('41 pairs' in l and float(l.split('paired_delta=')[1].split()[0])>0 for l in lines)
print('Independent fold guards, paired winners and selected binary hashes pass.')
def prior(n,var):
 return {(a['stop'],a['m']):[p[1] for p in a['steps']] for a in parse(b/(n+'.log')) if a['op']=='verify' and a['variant'].split('/')[-1]==var}
for n,var,arm in [('jointWave1','fast','fast'),('jointWave1','fast','pathb'),('jointWave2c','turbo','int8b')]:
 base=prior(n,var);current=prior('jointPathB',arm)
 dif=[key for key,v in current.items() if v!=base.get(key)]
 print(arm,'fixed total',len(current),'common',len(current.keys()&base.keys()),'difference',dif)
 assert not dif
