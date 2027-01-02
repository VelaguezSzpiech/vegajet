from pathlib import Path
import sys,re,datetime,json,os,itertools
D=Path(os.environ['HY_BUILDS'])/'astra3'
seen={s.split('\t')[1] for s in Path('CLIMB.tsv').read_text().splitlines()}
load=lambda v:json.loads((D/v/'results-1.json').read_text())
ref=load('wbase')
for f in sys.argv[1:]:
 for s in Path(f).read_text().splitlines():
  if re.fullmatch('w[24][0-9]+',s):v=s
  if not re.fullmatch('[0-9]+[.][0-9]+',s) or v in seen:continue
  if load(v)['version']!=ref['version']:continue
  log=Path(v+'.log'); text=log.read_text(); assert text.count(' equal')==(6 if v[1]=='4' else 3) and 'weighted' in text
  opt=int(v[2:]);desc='pipeline first records' if opt>=4096 else 'rotate shared groups' if opt>=128 else 'first weights before activations' if opt&32 else 'scale before data' if opt&16 else 'reverse activation loads' if opt&8 else 'shift sixteen lane blocks'
  t=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M');seen.add(v)
  with open('CLIMB.tsv','a') as out: print(t,v,desc+' '+str(opt),s,'equal','no',ref['version'],sep='\t',file=out)
  print(v,s)
def scores(v,n):
 d=load(v);assert d['version']==ref['version'];return [sum(d['cases'][f'{c}-{k}'][0]*41*w/75 for k,w in ([(2,16)] if n==2 else [(3,14),(4,31)])) for c in range(3)]
rows=[{v:scores(v,k) for v in seen|{'wbase'} if v=='wbase' or re.fullmatch('w'+str(k)+'[0-9]+',v)} for k in (2,4)]
def total(combo):return max(map(sum,zip(*(r[v] for r,v in zip(rows,combo)))))
best=min((total(combo),combo) for combo in itertools.product(*rows));print('best',best,'gain',total(['wbase']*2)-best[0])
