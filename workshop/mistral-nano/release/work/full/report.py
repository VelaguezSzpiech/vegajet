"""Summarize measured timings without treating hidden output or cached context as new text."""
import json,re,statistics,sys
from pathlib import Path
lines=Path(sys.argv[1] if len(sys.argv)>1 else 'live.log').read_text().splitlines()
rows=[]
points=[]
for line in lines:
    m=re.search(r'lane (\d+) prefill (\d+)/(\d+) at (\d+) ms',line)
    if m: points.append(tuple(map(int,m.groups())))
    if line.startswith('NANO_METRICS '):
        rows.append(json.loads(line.split(' ',1)[1]))
def span(v):
    return [round(f(v),2) for f in (min,statistics.median,max)]
if len(points)>1:
    rates=[(b[1]-a[1])*1000/(b[3]-a[3]) for a,b in zip(points,points[1:]) if b[0]==a[0] and b[1]>a[1]]
    print('cold history',points[-1][1],'first interval',round(rates[0],1),'latest',round(rates[-1],1),'tok/s')
def show(name,batch):
    if not batch:return
    num=sum(x['generated']-1 for x in batch)
    drafted=sum(x['drafted'] for x in batch)
    accepted=sum(x['accepted'] for x in batch)
    print(name,len(batch),'requests',num,'decode tokens',accepted,'of',drafted,'verified drafts accepted')
    for key in ('prompt','cached','prefill_ms','decode_ms','generated','visible'):
        print(key,span([x[key] for x in batch]))
    active=[x for x in batch if x['decode_ms']>0]
    for key,first in [('generated',1),('visible',0)]:
        if active:print(key,'per second',span([1000*(x[key]-first)/x['decode_ms'] for x in active]))
    print('length stops',sum(x['finish']=='length' for x in batch))
for name,start,end in [('cold',1,1),('clone',2,9),('Pi eight',10,17),('Pi two more',18,19),('Pi ten returning',20,29)]:
    show(name,[x for x in rows if start<=int(x['id'])<=end])
for line in lines:
    if line.startswith(('turn ','cards released','exact cloned')): print(line)
