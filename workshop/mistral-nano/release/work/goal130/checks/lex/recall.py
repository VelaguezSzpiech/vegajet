import os,json,sys
from pathlib import Path
w=Path(__file__).resolve().parents[2];os.chdir(w)
sys.path.insert(0,str(w.parents[1]/'src/tools/m5n'))
from nano import Tekken,TOKENIZER,message
tok=Tekken(TOKENIZER);r={}
for path in ('whole.log','lex8.log'):
 side=None
 for l in open(path):
  f=l.split()
  if not f:continue
  if f[0]=='RECALL':
   side=int(f[1]);r[path,side]={}
  if f[0] in ('CLOCKS','ARMGO'):side=None
  if side is not None and f[0]=='VJ_M5N_RESULT':
   d=json.loads(l.split(' ',1)[1]);r[path,side][d['id']]=d['ids']
for s in (1,3):
 base=r['whole.log',s if s==3 else 0];arm=r.get(('lex8.log',s),{})
 print(s,len(arm),'prior same lanes',sum(ids==base[i] for i,ids in arm.items()),'lengths',sorted(set(len(ids) for ids in arm.values())))
 if len(arm)==10:
  for i,ids in arm.items():
   t=message(tok,ids)['content'].lower().strip()
   assert all(k in t for k in ('conductor','70dc','74dc'))
  print('sample',repr(t[:220]))
