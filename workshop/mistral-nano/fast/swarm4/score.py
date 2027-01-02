"""One resident batch for the factory. Climb's statistic is native ms/token
including hidden output on the historical C10 question. Its noise is measured
from the archived warm pair. Promotion separately requires C8 and C10, genuine
visible workload rates, raw self parity, quality, LoRA timing and hardware.
"""
from pathlib import Path
import sys,subprocess,json,statistics,os
root=Path(__file__).absolute().parent
os.chdir(root)
arms=sys.argv[1:]
def result(rows,quality):
 assert len(rows)==10 and sorted(q['id']for q in rows)==list(range(10))
 assert all(q['cached_tokens']==249984 and len(q['ids'])==256 and q['prompt_tokens']>=250000 for q in rows)
 print(json.dumps(dict(cases={'native_C10':statistics.median(q['decode_ms'] for q in rows)/255},exact=bool(quality))))
if arms==['base','base']:
 # Only used to initialize the noise estimate. Fresh paired control is
 # mandatory for "try", never compare a new run to this historical speed.
 batches=[]; batch=None
 for l in open(root.parent.parent/'release/work/goal130/sparse7.log'):
  if l.startswith('ARMGO '):
   batch=[] if l.split()==['ARMGO','250007','1','2','5'] else None
  if l.startswith('VJ_M5N_RESULT ') and batch is not None:
   batch.append(json.loads(l.split(' ',1)[1]))
   if len(batch)==10:batches.append(batch);batch=None
 assert len(batches)==2
 for b in batches:result(b,True)
 sys.exit(0)
if sorted(arms)!=sorted(['base','q8','turbo0','turbo','max']):raise ValueError('incomplete batch')
if not Path('live.log').exists():
 rc=subprocess.call(['bash','submit-wave'])
 if rc:sys.exit(rc)
if 'S4_COMPLETE ' not in Path('live.log').read_text():raise RuntimeError('warm batch incomplete')
rc=subprocess.call(['python3','-IB','analyze.py'],stdout=open('analysis.log','w'))
if rc:sys.exit(rc)
q=json.loads(Path('promotion.json').read_bytes())
rows=json.loads(Path('turns.json').read_bytes())
for name in arms:
 runs=[t['responses']for t in rows if t['arm']==name and t['c']==10 and t['op']=='native']
 assert len(runs)==2
 merged=[dict(x)for x in sorted(runs[0],key=lambda q:q['id'])]
 for x,y in zip(merged,sorted(runs[1],key=lambda q:q['id'])):
  x['decode_ms']=(x['decode_ms']+y['decode_ms'])/2
 result(merged,q[name]['eligible'])
