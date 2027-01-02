from pathlib import Path
import sys,re,datetime,json,os,itertools
D=Path(os.environ['HY_BUILDS'])/'astra3'
seen={s.split('\t')[1] for s in Path('CLIMB.tsv').read_text().splitlines()}
for f in sys.argv[1:]:
 for s in Path(f).read_text().splitlines():
  if re.fullmatch('f[234][0-9]+',s):v=s
  if not re.fullmatch('[0-9]+[.][0-9]+',s) or v in seen:continue
  log=Path(v+'.log'); text=log.read_text(); assert text.count(' equal')==3 and 'weighted' in text
  opt=int(v[2:]);desc='rotate joined blocks' if opt>=16 else 'refill each chain' if opt&8 else 'reverse two data halves' if opt&4 else 'order scales data activations'
  t=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M');seen.add(v)
  with open('CLIMB.tsv','a') as out: print(t,v,desc+' '+str(opt),s,'equal','no',sep='\t',file=out)
  print(v,s)
def scores(v,k):
 d=json.loads((D/v/'results.json').read_text())['cases'];return [d[f'{c}-{k}'][0]*41*[16,14,31][k-2]/75 for c in range(3)]
rows=[{v:scores(v,k) for v in seen|{'fbase'} if v=='fbase' or re.fullmatch('f'+str(k)+'[0-9]+',v)} for k in (2,3,4)]
def total(combo):return max(map(sum,zip(*(r[v] for r,v in zip(rows,combo)))))
best=min((total(combo),combo) for combo in itertools.product(*rows));print('best',best,'gain',total(['fbase']*3)-best[0])
