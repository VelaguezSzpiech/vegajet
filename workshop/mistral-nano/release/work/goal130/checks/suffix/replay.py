"""Non-generative, per-lane counterfactual. Inputs are never printed or written."""
import numpy as np,struct,json
from pathlib import Path
from collections import defaultdict, Counter
W=Path(__file__).resolve().parents[2]
def prompts():
 with (W.parent/'production/fixture/private.bin').open('rb') as f:
  for _ in range(10):
   n=int.from_bytes(f.read(4),'little')
   assert 249984<n<250100
   yield np.fromfile(f,'<i4',n)
def recordings():
 active=False
 for l in (W/'sparse7.log').open():
  if l.startswith('ARMGO '):
   ctx,side,k,pol=map(int,l.split()[1:]);active=ctx==250007 and side in (1,3) and (k,pol) in [(2,5),(1,0)]
   steps=[];pending=[];records={}
  if not active:continue
  if l.startswith('LANE '):
   r,i,pos,keep,depth=map(int,l.split()[1:]);pending.append((i,pos-keep,keep,depth))
  elif l.startswith('STEP '):
   _,r,a,m,y,v,d,stamp=l.split();a,m,y=map(int,[a,m,y])
   assert len(pending)==a and sum(x[2] for x in pending)==y and sum(1+x[3] for x in pending)==m
   if a==10:steps.append((pending,m,y,float(v),float(d)))
   pending=[]
  elif l.startswith('VJ_M5N_RESULT '):
   x=json.loads(l.split(' ',1)[1]);records[x['lane']]=x
  elif l.startswith('VJ_M5N_LANES '):
   assert len(records)==10 and all(len(x['ids'])==256 for x in records.values())
   yield (side,k,pol),steps,records
   active=False

# Only this function proposes. Given a completed private history and MTP token,
# every candidate occurrence and its successor must predate the proposal.
def predict(history,proposed,prompt_len=0):
 assert len(history)>0
 ends=np.flatnonzero(history[:-1]==proposed)
 width=1
 ans={}
 while len(ends):
  follows=history[ends+1]
  mode,count=Counter(map(int,follows[::-1])).most_common(1)[0]
  best=(mode,len(ends),count,int(follows[-1]))
  if width==1:ans['one']=best
  if width==2:ans['two']=best
  ans['long']=(width,*best)
  ans['source']=bool(ends[-1]+1<prompt_len),bool(ends[0]+1<prompt_len)
  if width>=32 or width>len(history):break
  ends=ends[ends>=width];ends=ends[history[ends-width]==history[-width]]
  width+=1
 if not ans:return {}
 out={}
 for name in ['one','two']:
  if name in ans:out[name]=ans[name][0]
 length,mode,n,count,last=ans['long']
 for threshold in (1,2,3,4,5):
  if length>=threshold:
   out[f'L{threshold}']=mode
   out[f'R{threshold}']=last
   if count==n:out[f'U{threshold}']=mode
   if count*4>=n*3:out[f'Q{threshold}']=mode
 lastprompt,anyp=ans['source']
 for threshold in (1,2,3,4):
  if length>=threshold and count==n and lastprompt:out[f'P{threshold}']=mode
  if length>=4 or (length>=threshold and count==n and lastprompt):out[f'T{threshold}']=mode
  if length>=4 or (length>=threshold and count==n and not anyp):out[f'J{threshold}']=mode
 return out

phases=defaultdict(list)
first64=defaultdict(list)
def metrics():
 pr=list(prompts())
 result=defaultdict(list)
 for key,steps,records in recordings():
  cursor=[1]*10
  for roundid,(rows,m,y,v,d) in enumerate(steps,1):
   cases=[];miss=0
   for lane,prior,keep,k in rows:
    record=records[lane];hist=pr[int(record['id'])]
    assert len(hist)==record['prompt_tokens'] and prior==cursor[lane]
    cursor[lane]+=keep
    if k!=1 or prior>253:continue
    if keep==1:
     # Failed first proposal not logged. Charge zero rows, an optimistic concession.
     miss+=1;continue
    assert keep==2
    generated=np.array(record['ids'][:prior],np.int32)
    proposed=record['ids'][prior] # recover *only* the identically matched draft
    choices={}
    for size in (0,2048,250100):
     history=generated if size==0 else np.concatenate((hist[-size:],generated))
     for tag,cand in predict(history,proposed,len(history)-prior).items():choices[size,tag]=cand
    observed=record['ids'][prior+1] # used only after proposals are fixed
    cases.append({k:int(tok==observed) for k,tok in choices.items()})
   result[key].append((m,y,v,d,miss,cases))
   phases[key].append(roundid<=38)
   first64[key].append(sum(z[1] for z in rows)<640)
 return result
def report(result):
 for key,data in sorted(result.items()):
  a=np.array([row[:5]for row in data])
  m,y,v,d,miss=a.T;t=v+d
  n=len(t)
  print('ARM',key,'steps',n,'ms',round(t.mean(),5),'yield',round(y.mean(),5),'eligible accepted',sum(len(row[-1])for row in data),'failed',int(miss.sum()))
  def gain(h,c):return t.mean()-(t.sum()+c)*y.mean()/(y.sum()+h)
  print('new hits needed for .5 ms/round with free width',int(np.ceil(.5*y.sum()/(t.mean()-.5))))
  print('tail mode offers hits acc hit/round G0 G25 G50 Gw7 Gperfect')
  for size in (0,2048,250100):
   for label in ('one','two','L1','L2','L3','L4','L5','U1','U2','U3','R1','R2','Q1','Q2'):
    k=size,label
    offers=np.array([sum(k in x for x in row[-1])for row in data])
    hits=np.array([sum(x.get(k,0)for x in row[-1])for row in data])
    b=offers.sum();h=hits.sum()
    # W7 observed M15->M20 and M20->M30 slope. Interpolate through M20.
    hi=key[0]==1
    s1=(18.03459-15.30154)/5 if hi else (16.80932-14.68830)/5
    s2=(22.2759-16.40598)/10 if hi else (20.7051-15.45418)/10
    def cost(z):return (np.minimum(z,np.maximum(20-m,0))*s1+np.maximum(0,z-np.maximum(20-m,0))*s2).sum()
    print(size,label,b,h,*np.round([h/max(b,1),h/n,gain(h,0),gain(h,b*.25),gain(h,b*.50),gain(h,cost(offers)),gain(h,cost(hits))],4))
if __name__=='__main__':report(metrics())
