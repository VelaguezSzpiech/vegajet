#!/usr/bin/env python3
"""Keep old version rows immutable. Never rank mixed simulators together."""
import time,json
from pathlib import Path
v='d6476e8ccf61';b=Path('/srv/dev-bulk/builds/hy41/astra2');root=b/v
rows=[s.split('\t') for s in Path('CLIMB-r3.tsv').read_text().splitlines()]
labels={s[1]:s[2] for s in rows[1:]};old_order=[s[1] for s in rows[1:] if s[5]=='yes'];new=[]
ref=json.loads((root/'base/results.json').read_text());assert ref['version']==v
if (root/'early.json').exists():
 e=json.loads((root/'early.json').read_text());assert e['version']==v and e['dump']==ref['dump'] and e['pos']==100
 for n,ds in e['early_delta_us'].items():
  if int(n):new.append(((root/'early.json').stat().st_mtime,'early'+n,max(x+y for x,y in zip(e['reference_us'],ds)),True))
for p in root.glob('*/results.json'):
 name=p.parent.name;db=json.loads(p.read_text());assert db['version']==v and db['dump']==ref['dump'];score=db['scores']
 if name.startswith('val3-') and 'unshifted' not in db:
  if not (root/'early.json').exists():continue
  score=[x-y+z+d for x,y,z,d in zip(score,ref['scores'],e['reference_us'],e['early_delta_us']['32'])]
 if name.startswith('live-c4-'):labels[name]=(b/name[5:]/'change').read_text()
 if name.startswith('c4-'):labels[name]=(b/name/'change').read_text()
 ok=all(db[f'{r}-{l}-{i}'][2] for r in range(3) for l in (0,2) for i in range(4))
 new.append((p.stat().st_mtime,name,max(score),ok))
for i,r in enumerate(rows):r.append('simulator' if i==0 else '3d90b9a1ce3b')
best=float('inf');ranks={}
if (root/'live.json').exists():
 live=json.loads((root/'live.json').read_text());assert live['version']==v and live['dump']==ref['dump'] and live['pos']==100
 score=max(x+y for x,y in zip(live['reference_us'],live['early_delta_us']['32']));labels['live']='eng24 gate32 without QK reorder';new.append(((root/'live.json').stat().st_mtime,'live',score,True))
for p in (root/'qkg5').glob('g5-*.json'):
 db=json.loads(p.read_text());assert db['version']==v and db['dump']==ref['dump'];labels[p.stem]=db['label']
 new.append((p.stat().st_mtime,p.stem,max(db['scores']),db['equal']))
for t,name,score,ok in sorted(new,key=lambda a:(a[1].startswith(('live','g5-')),a[1].startswith('c4-'),a[0])):
 if name=='live':best=float('inf')
 keep=ok and round(score,3)<best
 if keep:best=round(score,3)
 if name in old_order:ranks[name]=score
 rows.append([time.strftime('%T',time.localtime(t)),name,labels[name],f'{score:.3f}','equal' if ok else 'differ','yes' if keep else 'no',v])
# R6 onward: score-v2 transfer estimates against the accepted live baseline.
best=round(max(x+y for x,y in zip(live['reference_us'],live['early_delta_us']['32'])),3)
for p in sorted((root/'s6').glob('*/*-*.json'),key=lambda f:f.stat().st_mtime):
 data=json.loads(p.read_text());assert data['version']==v and data['model']=='v2'
 score=round(max(data['scores']),3);ok=data['equal'];keep=ok and score<best
 if keep:best=score
 rows.append([time.strftime('%T',time.localtime(p.stat().st_mtime)),f's6-{p.parent.name}-{p.stem}',f"{p.parent.name} gate {data['window']}W {data['sparse']}S early",f'{score:.3f}','equal' if ok else 'differ','yes' if keep else 'no',v])
Path('CLIMB.tsv').write_text(''.join('\t'.join(r)+'\n' for r in rows))
missing=set(old_order)-set(ranks);print('missing',missing)
if not missing:print('rank unchanged',sorted(ranks,key=lambda k:-ranks[k])==old_order)
print('changed bits', [n for _,n,_,ok in new if not ok]);print('new',len(new),'best',best)
