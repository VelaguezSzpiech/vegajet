#!/usr/bin/env python3
import json, time
from pathlib import Path
B=Path('/srv/dev-bulk/builds/hy41/astra2')
if Path('CLIMB-r3.tsv').exists():
 import runpy
 runpy.run_path('record4.py',run_name='__main__')
 raise SystemExit(0)
labels={'base':'eng18 real packed attention chain','stock':'rebuild unmodified query as control','rot4':'four gate groups before attention','rot16':'sixteen gate groups before attention','rot48':'forty-eight gate groups before attention','stripe2':'two gates after each core','stripe4':'four gates after each core','triple':'three records in gate pipeline','ahead7':'seven final rows in flight','ahead6':'six final rows in flight','ahead3':'three final rows in flight','fold':'head major attention group order','freeq':'relax scheduling after query addition','valone':'only consuming wave reads gate','valfree':'schedule gate with matrix requests','vallate':'load gate after value reduction','qkzip':'rotary group after each head','qkrot6':'six rotary groups dispatched first','qkrot22':'all rotary groups dispatched first'}
for i in range(1,5):labels['qkload'+str(i)]=f'frontload {i} K record chunks'
labels.update(qkuni='single product path all quarters',qkuniskip='unified product skips rotary keys',qkmajor='head varies before product quarter')
for i in range(3):labels['qkshift'+str(i)]=f'rotary quarter in slot {i}'
labels.update(qkfirst='dispatch short rotary groups directly',qkfirstfix='unroll both optional normalization pieces',qkfirstseq='independent scalar rotary first predicates',qkfirstfixseq='scalar roles plus normalization unroll')
for v,t in [('rowfirst','cache row before rotary groups'),('rowmid','cache row behind rotary groups'),('rev','reverse order of full products'),('qkload1','early K beside rotary first')]:labels['qkfirstseq-'+v]=t
keep=1e9
lines=['time\tvariant\tchange\tus_step\tbits\tkept']
for p in sorted(B.glob('*/results.json'),key=lambda p:(p.parent.name!='base',p.stat().st_mtime)):
 v=p.parent.name
 if (p.parent/'change').exists():labels[v]=(p.parent/'change').read_text().strip()
 db=json.loads(p.read_text());n=max(db['scores']);equal=all(db[f'{r}-{l}-{i}'][2] for r in range(3) for l in (0,2) for i in range(4));ok=equal and n<keep
 if ok:keep=n
 lines.append('\t'.join([time.strftime('%T',time.localtime(Path('base.log').stat().st_mtime if v=='base' else p.stat().st_mtime)),v,labels[v],f'{n:.3f}','equal' if equal else 'differ','yes' if ok else 'no']))
for log in [Path('early.log'),Path('early2.log')]:
 if not log.exists():continue
 results={}
 for row in log.read_text().splitlines():
  p=row.split()
  if p[:1]==['rank'] and p[3]!='0' and p[-1]=='True':results.setdefault(p[3],{})[p[1]]=float(p[-3])
 for n,vals in results.items():
  if len(vals)!=3:continue
  lines.append('\t'.join([time.strftime('%T',time.localtime(log.stat().st_mtime)),'early'+n,f'move {n} window tiles earlier',f'{max(vals.values()):.3f}','equal','no']))
keep=1e9
final=[lines[0]]
for row in sorted(lines[1:],key=lambda row:row[:8]):
 cols=row.split('\t');k=float(cols[3]);ok=k<keep and cols[4]=='equal';cols[5]='yes' if ok else 'no'
 if ok:keep=k
 final.append('\t'.join(cols))
Path('CLIMB.tsv').write_text('\n'.join(final)+'\n')
