#!/usr/bin/env python3
import json,sys,re,subprocess as sp,statistics,datetime
from pathlib import Path
w=Path(__file__).resolve().parent;r=w.parents[1];s=r/'sprint-1227b';sys.path.insert(0,str(w.parent/'src/tests/hy41_sprint'))
from compare import compare
name=sys.argv[1];manifest=json.loads((w/(name+'.json')).read_text());log=w/'cards'/(name+'.log');text=log.read_text()
if 'SPRINT PASS ' not in text or '1 passed' not in (w/(name+'.runner')).read_text():sys.exit('refuse: missing PASS')
if any(row.split('\t')[2:3]==['RESULT'] and row.split('\t')[3:4]==[name] for row in (w/'LOOP.tsv').read_text().splitlines()):sys.exit('already recorded')
job=re.search('^job (\\w+)',text,re.M)[1]
if manifest['case']!='needle8':
 tag=manifest['case']; checks={'short':'ok    copy','prefix':'PASS prefix raw','omp24':'OMP_RESULT'}
 assert checks[tag] in text
 cause=f'{tag}: guarded job success, see {name}.log; no speed claim'
 sp.run([r/'loop.py','spd','RESULT',name,'0','0',cause],check=True)
 with (s/'LEDGER.tsv').open('a') as f:print(datetime.datetime.now(datetime.timezone.utc).strftime('%T'),'D',name,0,'8c872fe2',manifest['commit'][:8],'bash ../work/test.sh '+name,'verified '+cause,job,'review output',sep='\t',file=f)
 sys.exit()
compare(w/'cards/A-needle8-01.log',log,3)
def metrics(n):
 txt=(w/'cards'/(n+'.log')).read_text()
 def matches(pattern):return re.findall(pattern,txt,re.M)
 assert '6 of 6 facts' in txt
 raw=int(matches('^MEASURED VERIFY .* rows 1: 399 passes, .*?median (\\d+)')[0]);v4=int(matches('^MEASURED VERIFY .* rows 4: .*?median (\\d+)')[0]);tps=matches('^ok .*?([0-9.]+) tok/s'); assert len(tps)==3
 return raw,v4,','.join(tps)
raw,v4,tps=metrics(name); proof=manifest.get('proof');print(raw,v4,tps)
forecast=measured=0;cause='Exact only: 1546 output ids and 3 hashes match, 6/6; no speed claim.'
if proof:
 cause=f'Paired 8K arm {name}, same 1546 ids and 3 hashes, 6/6; raw and first verify4 medians {raw}/{v4} us, first/next/raw tps {tps}'
 if proof == 'hy41-reader-pair':
  def read(n):return float(re.search(r'^PROMPT case .*7702 tokens, .*reading ([0-9.]+) ms', (w/'cards'/(n+'.log')).read_text(),re.M)[1])
  cause+=f'; 7702 read {read(name)}ms'
  if len(sys.argv)>2: forecast=10000;measured=round((read(sys.argv[2])-read(name))*1000/60,1)
 elif len(sys.argv)>2:
  ref=metrics(sys.argv[2]);i=int(sys.argv[3]);forecast=float(sys.argv[4]);measured=ref[i]-(raw,v4)[i];cause+=f'; provisional vs {sys.argv[2]} only'
sp.run([r/'loop.py','spd','RESULT',name,str(forecast),str(measured),cause],check=True)
with (s/'LEDGER.tsv').open('a') as f:print(datetime.datetime.now(datetime.timezone.utc).strftime('%T'),'D',name,forecast/1000,'8c872fe2',manifest['commit'][:8],'bash ../work/test.sh '+name,'verified '+cause,job,'continue paired/exact queue after cooldown',sep='\t',file=f)
