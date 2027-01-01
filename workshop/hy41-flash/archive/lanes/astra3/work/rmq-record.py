from pathlib import Path
import sys,re,datetime
seen={s.split('\t')[1] for s in Path('CLIMB.tsv').read_text().splitlines()}
for f in sys.argv[1:]:
 for s in Path(f).read_text().splitlines():
  if re.fullmatch('r[234][0-9]+',s):v=s
  if not re.fullmatch('[0-9]+[.][0-9]+',s) or v in seen:continue
  log=Path(v+'.log'); text=log.read_text(); assert text.count(' equal')==6 and 'weighted' in text
  opt=int(v[2:]);desc='uniform overflow split condition' if not opt else 'swap initial weight and input' if opt==8 else 'advance normalization scale' if opt<8 else 'change input column width' if opt>=96 else ['rotate waves by head','rotate waves by tile','permute heavy query groups','rotate query groups'][opt//8-8]
  t=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M');seen.add(v)
  with open('CLIMB.tsv','a') as out: print(t,v,desc,s,'equal','no',sep='\t',file=out)
  print(v,s)
