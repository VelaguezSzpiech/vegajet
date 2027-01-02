import os,sys,json,statistics as st
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,os.environ['T'])
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER)
w=Path(os.environ['W'])
p=w/sys.argv[1]
samples=[json.loads(l) for l in p.with_suffix('.jsonl').read_text().splitlines() if l.endswith(']')]
print('peak GiB J M',max(max(x[1]) for x in samples),*[max(max(t[j] for t in x[2].values()) for x in samples) for j in (0,1)])
arms=[]; arm=None; tags=defaultdict(dict)
for l in p.with_suffix('.log').read_text().splitlines():
 f=l.split()
 if not f:continue
 if f[0]=='ARMGO':
  arm=(f[1:],[],[]);arms.append(arm);ex=[];lanes=[]
 elif f[0]=='EXPERT':ex=list(map(int,f[2:]))
 elif f[0]=='LANE':lanes.append(tuple(map(int,f[2:])))
 elif f[0]=='STEP':
  rnd,n,m,nt=map(int,f[1:5]);v,d,t=map(float,f[5:])
  assert len(lanes)==n and sum(x[2] for x in lanes)==nt
  arm[1].append((lanes,m,v,d,t,ex));lanes=[];ex=[]
 elif f[0]=='VJ_M5N_RESULT' and arm:arm[2].append(json.loads(l.split(' ',1)[1]))
 elif f[0]=='TAG_MRI':tags[int(f[1]),int(f[2])][f[3]]=float(f[4])
 elif f[0] in ('ARM','FINISH'):print(l)
print('window confidence depth capture med min visible tok/rd draft10')
assert len(arms)==14
for key,steps,results in arms:
 if len(results)!=10:raise ValueError('incomplete arm')
 rates=[];vis=[]
 for r in results:
  ids=r['ids'];assert len(ids)==256 and r['cached_tokens']==249984
  body=ids[:-1] if ids[-1]==tok.eos else ids
  if body[:1]==[tok.special['[THINK]']]:
   end=tok.special['[/THINK]'];body=body[body.index(end)+1:] if end in body else []
  rates.append(255000/r['decode_ms']);vis.append(len(body)*1000/r['decode_ms'])
 assert len({r['id'] for r in results})==10
 print(*key,*[round(x,4) for x in (st.median(rates),min(rates),st.median(vis),2550/sum(len(s[0]) for s in steps),st.mean(s[3] for s in steps if len(s[0])==10))])
 if key[:3]!=['128','0.800','2']:continue
 for a,b in [(2,64),(65,256)]:
  total=hits=wt=wall=width=unique=draft=0;ss=set()
  for lanes,m,v,d,t,ex in steps:
   for lane,pos,made,k in lanes:
    ct=max(0,min(pos,b)-max(pos-made,a-1))
    if not ct:continue
    z=ct/made;wt+=z;total+=ct;hits+=ct-int(a<=pos<=b)
    wall+=z*(v+d);draft+=z*d;width+=z*m;unique+=z*st.mean(ex) if ex else 0
    ss.add(min(range(len(samples)),key=lambda i:abs(samples[i][0]-t)))
  assert total==10*(b-a+1)
  print(a,b,'ms draft yield accepted width uniq',*[round(x/wt,4) for x in (wall,draft,total,hits,width,unique if key[-1]=='1' else float('nan'))],'sclk',*[round(st.mean(samples[i][3][j] for i in ss)) for j in range(3)],'hbm',*[max(samples[i][2][bus][1] for i in ss) for bus in ('0c','45','48')])
for (m,r),ts in tags.items():
 if r!=0 or m==10:continue
 print(m,[(k,round(v,4)) for k,v in ts.items() if k.startswith(('tile','reduce','vocab','vred'))])
