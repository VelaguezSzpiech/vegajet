#!/usr/bin/env python3
import json,sys,re,datetime,subprocess as sp
from pathlib import Path
w=Path(__file__).resolve().parent;r=w.parents[1];s=r/'sprint-1227b';sys.path.insert(0,str(w.parent/'src/tests/hy41_sprint'))
from compare import compare
names=['P-A1','P-B1','P-A2']
def metrics(n):
 txt=(w/'cards'/(n+'.log')).read_text(); compare(w/'cards/A-needle8-01.log',w/'cards'/(n+'.log'),3)
 assert '6 of 6 facts' in txt and '1 passed' in (w/(n+'.runner')).read_text()
 t=float(re.search('^PROMPT case .*7702 tokens, .*reading ([0-9.]+) ms',txt,re.M)[1]); tt=float(re.search(r'^ok +needle .*?in ([0-9.]+) s',txt,re.M)[1]); return t,tt
a,b,c=map(metrics,names);delta=round(((a[0]+c[0])/2-b[0])*1000/60,1)
summary=f'P matched 8K: read ms {a[0]}/{b[0]}/{c[0]}, prompt seconds {a[1]}/{b[1]}/{c[1]}, mean A minus B {delta} us/128 across 60 complete pairs +22 token tail; IDs/hashes and 6/6 exact'
print(summary)
if len(sys.argv)>1:
 cause=summary+'; '+sys.argv[1]
 sp.run([r/'loop.py','spd','CARD',names[1]],check=True);sp.run([r/'loop.py','spd','LEARN','10000',str(delta),cause],check=True)
 with (s/'LEDGER.tsv').open('a') as f:print(datetime.datetime.now(datetime.timezone.utc).strftime('%T'),'D','P paired',10,'8c872fe2','f0de45c8','reader_result.py','verified '+cause,','.join(names),'review for merge',sep='\t',file=f)
