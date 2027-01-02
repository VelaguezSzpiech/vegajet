from pathlib import Path
import os,json,statistics as st,sys,collections as c
sys.path.insert(0,os.environ['T'])
from nano import Tekken,TOKENIZER,message
tok=Tekken(TOKENIZER);w=Path(os.environ['W']);name=sys.argv[1]
g=c.defaultdict(list);arm=None;sets=c.defaultdict(dict);group=None;clocks={};q=0
for l in (w/(name+'.log')).open():
 f=l.split()
 if not f:continue
 if f[0]=='ARMGO':
  group=None
  arm=tuple(map(int,f[1:]));g[arm].append([])
 elif f[0]=='STEP' and arm is not None and f[2]=='10':
  g[arm][-1].append((float(f[5]),float(f[6]),int(f[3]),int(f[4])/10))
 elif f[0].endswith('RECALL'):group=l.strip();arm=None
 elif f[0] in ('CLOCKS','TEACH','FINISH'):group=None;arm=None
 elif f[0]=='VJ_M5N_RESULT' and group is not None:
  r=json.loads(l.split(' ',1)[1]);assert r['id'] not in sets[group]
  v=message(tok,r['ids'])['content'].lower()
  sets[group][r['id']]=(sum(x in v for x in ('conductor','70dc','74dc')),len(r['ids']),r['cached_tokens'])
for k,a in g.items():
 if not all(a):continue
 steps=[x for run in a for x in run]
 verify,draft,m,n=map(st.mean,zip(*steps))
 print(k,len(steps),'verify draft step M yield ms/token',*[round(x,5) for x in (verify,draft,verify+draft,m,n,(verify+draft)/n)])
for group,v in sets.items():print(group,sorted(v.items()),'pass',sum(x[0]==3 for x in v.values()))
