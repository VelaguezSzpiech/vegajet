from pathlib import Path
import sys,re,datetime,json,os
D=Path(os.environ['HY_BUILDS'])/'astra3';version='d6476e8ccf61'
seen={s.split('\t')[1] for s in Path('CLIMB.tsv').read_text().splitlines() if s.endswith(version)}
for f in sys.argv[1:]:
 for s in Path(f).read_text().splitlines():
  if re.fullmatch('m(18|21|23)[0-9]+',s):v=s
  if not re.fullmatch('[0-9]+[.][0-9]+',s) or v in seen:continue
  log=Path(v+'.log');text=log.read_text();assert text.count(' equal')==3 and version in text
  mode,b=divmod(int(v[3:]),64);desc=['shift metadata loads','retain exact interval','retain strip bounds','broadcast boosts','broadcast and retain'][mode] if mode<5 else 'plan table quarter flags'
  t=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M');seen.add(v)
  with open('CLIMB.tsv','a') as out: print(t,v,desc+' '+str(mode-4 if mode>=5 else b),s,'equal','no',version,sep='\t',file=out)
  print(v,s)
for fmt in (21,18,23):
 def gain(v,order):
  def read(arm):return json.loads((D/(arm+order)/'us.json').read_text())[str(fmt)]
  return sum(w*(a-b) for w,a,b in zip((16,14,31),read('va3t2' if fmt==23 else 'base'),read(v)))*{21:11,18:7,23:23}[fmt]/75
 vs=[v for v in seen if v.startswith('m'+str(fmt))];print(fmt,sorted([(round(gain(v,''),3),v) for v in vs],reverse=True)[:5])
