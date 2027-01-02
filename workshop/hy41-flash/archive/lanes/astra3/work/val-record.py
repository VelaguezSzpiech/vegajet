from pathlib import Path
import sys,re,datetime
seen={s.split('\t')[1] for s in Path('CLIMB.tsv').read_text().splitlines()}
for f in sys.argv[1:]:
 for s in Path(f).read_text().splitlines():
  if re.fullmatch('l[234][0-9]+',s):v=s
  if not re.fullmatch('[0-9]+[.][0-9]+',s) or v in seen:continue
  log=Path(v+'.log'); text=log.read_text(); assert text.count(' equal')==6 and 'weighted' in text
  mode,opts=divmod(int(v[2:]),16);desc=['single read all rows','schedule original pairs','independent row wave teams','interleave neighboring row pairs'][mode]
  t=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M');seen.add(v)
  with open('CLIMB.tsv','a') as out: print(t,v,desc+' '+str(opts),s,'equal','no',sep='\t',file=out)
  print(v,s)
