#!/usr/bin/env python3
import json,sys,re,datetime,subprocess as sp
from pathlib import Path
w=Path(__file__).resolve().parent;r=w.parents[1];s=r/'sprint-1227b';sys.path.insert(0,str(w.parent/'src/tests/hy41_sprint'))
from compare import compare
prefix=sys.argv[1]; i=int(sys.argv[2]); forecast=float(sys.argv[3]); names=[prefix+'-'+n for n in ('A1','B2' if prefix=='S' else 'B1','A2')]
def metrics(n):
 txt=(w/'cards'/(n+'.log')).read_text(); compare(w/'cards/A-needle8-01.log',w/'cards'/(n+'.log'),3)
 def matches(pattern):return re.findall(pattern,txt,re.M)
 assert '6 of 6 facts' in txt and '1 passed' in (w/(n+'.runner')).read_text()
 raw=int(matches('^MEASURED VERIFY .* rows 1: 399 passes, .*?median (\\d+)')[0]);v4=int(matches('^MEASURED VERIFY .* rows 4: .*?median (\\d+)')[0]);tps=matches('^ok .*?([0-9.]+) tok/s'); assert len(tps)==3
 return raw,v4,','.join(tps)
a,b,c=map(metrics,names);delta=[(a[k]+c[k])/2-b[k] for k in (0,1)]
summary=f'{prefix} matched 8K: raw us {a[0]}/{b[0]}/{c[0]}, verify4 {a[1]}/{b[1]}/{c[1]}, mean A minus B {delta[0]}/{delta[1]} us; all ids/hashes and 6/6 exact'
print(summary)
if len(sys.argv)>4:
 cause=summary+'; '+sys.argv[4]
 sp.run([r/'loop.py','spd','CARD',names[1]],check=True);sp.run([r/'loop.py','spd','LEARN',str(forecast),str(delta[i]),cause],check=True)
 with (s/'LEDGER.tsv').open('a') as f:print(datetime.datetime.now(datetime.timezone.utc).strftime('%T'),'D',prefix+' paired',forecast/1000,'8c872fe2',json.loads((w/(names[1]+'.json')).read_text())['commit'][:8],'pair.py '+prefix,'verified '+cause,','.join(names),'review for merge',sep='\t',file=f)
