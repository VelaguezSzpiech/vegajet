from pathlib import Path
import sys,re,datetime,json,os,itertools
D=Path(os.environ['HY_BUILDS'])/'astra3'
seen={s.split('\t')[1] for s in Path('CLIMB.tsv').read_text().splitlines()}
for f in sys.argv[1:]:
 for s in Path(f).read_text().splitlines():
  if re.fullmatch('i[234][0-9]+',s):v=s
  if not re.fullmatch('[0-9]+[.][0-9]+',s) or v in seen:continue
  log=Path(v+'.log'); text=log.read_text(); assert text.count(' equal')==6 and 'weighted' in text
  opt=int(v[2:]);desc='stage to SIMD mapping' if opt>=1024 else 'shift second pair phase' if opt>=512 else 'rotate waves by group' if opt&32 else 'earlier scale refill' if opt&16 else 'half scalar width' if opt&4 else 'schedule pairs and weights'
  t=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M');seen.add(v)
  with open('CLIMB.tsv','a') as out: print(t,v,desc+' '+str(opt),s,'equal','no',sep='\t',file=out)
  print(v,s)
def scores(v,k):
 d=json.loads((D/v/'results.json').read_text())['cases'];return [sum(d[f'{c}-{k}-{l}'][0]*n for l,n in ((0,12),(2,30)))*[16,14,31][k-2]/75 for c in range(3)]
rows=[{v:scores(v,k) for v in seen|{'ibase'} if v=='ibase' or v.startswith('i'+str(k))} for k in (2,3,4)]
def total(combo):return max(map(sum,zip(*(r[v] for r,v in zip(rows,combo)))))
best=min((total(combo),combo) for combo in itertools.product(*rows));print('best',best,'gain',total(['ibase']*3)-best[0])
