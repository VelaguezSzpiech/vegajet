from pathlib import Path
import os,json,statistics as st,sys,re
sys.path.insert(0,os.environ['T'])
from nano import Tekken,TOKENIZER,message
tok=Tekken(TOKENIZER);w=Path(os.environ['W']);name=sys.argv[1]
def data(l):return json.loads(l.split(' ',1)[1])
gold={}
for l in Path('finalcheck.log').open():
 if l.startswith('VJ_M5N_RESULT '):
  r=data(l);gold[r['id']]=r['ids']
  if len(gold)==10:break
arms=[];rec=[];out=None;clocks={};maps={}
for l in (w/(name+'.log')).open():
 f=l.split()
 if not f:continue
 if f[0]=='ARMGO':
  key=tuple(map(int,f[1:]));out=[];draft=[];arms.append((key,out,draft))
 elif f[0]=='Q8RECALL':out=None;draft=[]
 elif f[0]=='RECALL':out=rec;draft=[]
 elif f[0]=='STEP' and int(f[2])==10:draft.append(float(f[6]))
 elif f[0]=='VJ_M5N_RESULT' and out!=None:out.append(data(l))
 elif f[0]=='CLOCKS':side=int(f[1]);out=None
 elif l.startswith('ARM wall'):
  m=int(f[2][5:]);clocks.setdefault((side,m),[]).append(float(f[5][5:]))
  print('wall',side,m,f[5],f[6],f[7])
 elif f[0] in ('TEACH','FINISH'):print(l.strip())
samples=[json.loads(l) for l in (w/(name+'.jsonl')).read_text().splitlines() if l.endswith(']')]
print('peak GiB J M',max(max(x[1]) for x in samples),*[max(max(t[j] for t in x[2].values()) for x in samples) for j in (0,1)])
print('ctx side K sched | median min visible tokens/round draft10 total matched cache min_len')
for key,out,draft in arms:
 if len(out)!=10:
  print('INCOMPLETE',key,len(out));continue
 assert len({r['id'] for r in out})==10
 rates=[];vis=[];t=steps=eq=0
 for r in out:
  ids=r['ids'];body=ids[:-1] if ids[-1]==tok.eos else ids
  if body[:1]==[tok.special['[THINK]']]:
   end=tok.special['[/THINK]'];body=body[body.index(end)+1:] if end in body else []
  rates.append((len(ids)-1)*1000/r['decode_ms']);vis.append(len(body)*1000/r['decode_ms'])
  t+=len(ids)-1;steps+=sum(r['k_hist'])
  if key[0]>249984:eq+=sum(a==b for a,b in zip(ids,gold[r['id']]))
 print(*key,'|',*[round(x,4) for x in (st.median(rates),min(rates),st.median(vis),t/steps,st.mean(draft))],t+10,eq,min(r['cached_tokens'] for r in out),min(len(r['ids']) for r in out))
 if t==2550:maps.setdefault(key,[]).append([st.median(rates),min(rates),st.median(vis),t/steps,st.mean(draft)])
print('recall',[(r['id'],sum(x in message(tok,r['ids'])['content'].lower() for x in ('conductor','70dc','74dc'))) for r in rec])
for k,v in maps.items():
 if len(v)>1:print('summary',k,[round(st.median(col),4) for col in zip(*v)])
for m in (20,30):
 for side in sorted(set(k for k,n in clocks if k>0 and n==m)):
  if (0,m) in clocks:print('saving',side,m,st.mean(clocks[0,m])-st.mean(clocks[side,m]))
