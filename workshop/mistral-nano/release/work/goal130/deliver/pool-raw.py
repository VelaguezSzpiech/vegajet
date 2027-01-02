import os,json,statistics as st,sys,hashlib
from pathlib import Path
w=Path(os.environ['W'])
sys.path.insert(0,os.environ['T'])
from nano import Tekken,TOKENIZER
from swarm_score import score
tok=Tekken(TOKENIZER);arm=None
def groups(log):
 rows=[];arm=None
 for l in log.open():
  if l.startswith('ARMGO '):
   assert not rows
   arm=list(map(int,l.split()[1:]))
  if arm and l.startswith('VJ_M5N_RESULT '):
   rows.append(json.loads(l.split(' ',1)[1]))
   if len(rows)==10:
    yield arm,sorted(rows,key=lambda r:r['id'])
    arm=None;rows=[]
 assert not rows
reference={}
for l in Path('finalcheck.log').open():
 if l.startswith('VJ_M5N_RESULT '):
  r=json.loads(l.split(' ',1)[1])
  reference[r['id']]=r['ids']
  if len(reference)==10:break
for side in [1,3]:
 rates=[];identities=[]
 for name in ['sparse7','lex8','map9']:
  for key,rows in groups(w/(name+'.log')):
   if key!=[250007,side,2,5]: continue
   a=score(rows,tok=tok)
   rates.append(a)
   ids=[r['ids'] for r in rows]
   identities.append(ids)
   print(name,side,a,'Q8 reference IDs',sum(x==y for i,row in enumerate(ids) for x,y in zip(row,reference[i])))
 assert len(rates)==6
 print('identical outputs',sum(x==identities[0] for x in identities))
 for col in rates[0]:
  v=[r[col] for r in rates]
  print(side,col,st.median(v),min(v),max(v))
