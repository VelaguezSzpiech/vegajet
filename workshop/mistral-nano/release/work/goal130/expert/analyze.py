from pathlib import Path
import statistics,json,sys
from collections import defaultdict
sys.path.insert(0,"../../../src/tools/m5n")
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER)
lines=Path('../q8.log').read_text().splitlines()
groups=[];arm=None;walls=defaultdict(list)
for l in lines:
 if l.startswith('ARMGO '):
  n,i,k,p=map(int,l.split()[1:]);arm=(n,i,k,p,[]);groups.append(arm)
 if l.startswith('RECALL'):arm=None
 if l.startswith('VJ_M5N_RESULT ') and arm:
  d=json.loads(l.split(' ',1)[1]);idx=d['ids'];body=idx[:-1] if idx[-1]==tok.eos else idx
  if body[:1]==[tok.special['[THINK]']]:
   z=tok.special['[/THINK]'];body=body[body.index(z)+1:] if z in body else []
  assert len(idx)==256
  arm[-1].append((255000/d['decode_ms'],1000*len(body)/d['decode_ms']))
 if l.startswith('CLOCKS '):side=int(l.split()[1])
 if l.startswith('ARM wall'):
  vals=dict(i.split('=') for i in l.split()[2:]);assert int(vals['diff'])==0 and float(vals['paused'])==0
  walls[side,int(vals['rows'])].append(float(vals['wall']))
 printme=False
med=statistics.median
assert all(len(a[-1])==10 for a in groups)
for s in (0,1):
 stat=[]
 for n,i,k,p,r in groups:
  if n>=249984 and k==2 and p==0 and i==s:
   a,b=zip(*r);stat.append((med(a),min(a),med(b)))
 print('ABBA 250k p0 k2 side',s,tuple(round(med(t),5) for t in zip(*stat)),len(stat))
for m in (20,30):
 a,b=(med(walls[s,m]) for s in (0,1))
 print('M',m,'base',a,'candidate',b,'delta',round(a-b,6))
print('All',len(groups),'arms have 10x256')
