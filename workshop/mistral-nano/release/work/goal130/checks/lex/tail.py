from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[2])
import json
cases=[]
for file in ['whole.log','lex8.log']:
 arms={};a=None
 for l in open(file):
  f=l.split()
  if not f:continue
  if f[0]=='ARMGO':
   key=tuple(map(int,f[1:]));a={};steps={};lanes={};arms.setdefault(key,[]).append((a,steps,lanes))
  if f[0] in ('CLOCKS','RECALL','Q8RECALL'):a=None
  if f[0]=='VJ_M5N_RESULT' and a is not None:
   r=json.loads(l.split(' ',1)[1]);a[r['id']]=r['ids']
  if f[0]=='STEP' and a is not None:steps[int(f[1])]=(int(f[2]),int(f[3]))
  if f[0]=='LANE' and a is not None:
   rd,lane,end,keep,k=map(int,f[1:])
   for pos in range(end-keep,end):lanes[(lane,pos)]=(rd,k)
 cases.append(arms)
for key,group in cases[1].items():
 ctx,side,K,pol=key
 if side<2:continue
 ref,rsteps,rmap=cases[0][ctx,3,K,5 if K==2 else 0][0]
 for no,(a,steps,mapping) in enumerate(group):
  if len(a)<10:continue
  diffs=[(q,t,i,j) for q,x in a.items() for t,(i,j) in enumerate(zip(x,ref[q])) if i!=j]
  if not diffs:
   print(key,no,'exact 2560')
  else:
   q,t,*_=diffs[0]
   rd,rd0=mapping[q,t][0],rmap[q,t][0]
   print(key,no,'diffs',len(diffs),'lane',q,'first',t+1,'M',steps[rd][1],rsteps[rd0][1],'recentM',[steps[z][1] for z in range(rd-4,rd+1)],[rsteps[z][1] for z in range(rd0-4,rd0+1)])
