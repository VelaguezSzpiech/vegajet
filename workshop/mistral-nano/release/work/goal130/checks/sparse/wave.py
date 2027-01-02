import os,json,statistics,sys
from pathlib import Path
w=Path(__file__).resolve().parents[2];os.chdir(w)
os.environ['B']=str(w.parent/'ten100.xSt4H2')
sys.path.insert(0,str(w.parents[1]/'src/tools/m5n'))
from nano import Tekken,TOKENIZER,message
tok=Tekken(TOKENIZER);gold={};A=[];G=[[] for i in range(5)];R=G[1];Q=G[0];a=None;rec=None
for l in (Path(os.environ['B'])/'finalcheck.log').open():
 if l.startswith('VJ_M5N_RESULT '):
  r=json.loads(l.split(' ',1)[1]);gold[r['id']]=r['ids']
  if len(gold)==10:break
for l in open('sparse7.log'):
 f=l.split()
 if not f:continue
 if f[0]=='ARMGO':
  rec=None
  a=dict(key=tuple(map(int,f[1:])),rows=[],steps=[],out=[]);A.append(a)
 if f[0]=='Q8RECALL':a=None;rec=Q
 if f[0]=='RECALL':a=None;rec=G[int(f[1])] 
 if f[0]=='CLOCKS':rec=None;a=None
 if a:
  if f[0]=='LANE':a['rows'].append(tuple(map(int,f[1:])))
  elif f[0]=='STEP':a['steps'].append(tuple(map(float,f[1:])))
  elif f[0]=='VJ_M5N_RESULT':a['out'].append(json.loads(l.split(' ',1)[1]))
 elif f[0]=='VJ_M5N_RESULT' and rec is not None:rec.append(json.loads(l.split(' ',1)[1]))
from collections import defaultdict
def baselines(path):
 by={}; grouped=[]; side=None; group=None
 for l in open(path):
  f=l.split()
  if not f:continue
  if f[0]=='ARMGO':key=tuple(map(int,f[1:]));group={};grouped.append((key,group))
  if f[0] in ('CLOCKS','RECALL','Q8RECALL'):group=None
  if f[0]=='VJ_M5N_RESULT' and group is not None:
   r=json.loads(l.split(' ',1)[1]);group[r['id']]=r['ids']
 for key,g in grouped:
  if len(g)!=10:continue
  if key[1]<=1:assert key not in by or g==by[key],key
  if key not in by:by[key]=g
 return by
lbase=baselines('whole.log')
sbase=baselines('q8.log')
def want_ids(ctx,side,K,pol):
 if ctx==250007:return lbase[ctx,(0 if (side&2)==0 else 3),K,(5 if K==2 else 0)]
 return sbase[ctx,1,K,0]

groups=defaultdict(list)
print('cohorts',len(A),'RECALL1',len(R),'RECALL3',len(G[3]))
A=[a for a in A if len(a['out'])==10]
errs=[];n=0;al=0;deltas=[]
for a in A:
 ctx,side,K,pol=a['key'];steps=a['steps'];n+=len(steps);al+=len(a['rows'])
 assert sorted(r['id'] for r in a['out'])==list(range(10))
 lanes=[[] for _ in range(10)];by_round=[[] for _ in steps]
 for x in a['rows']:lanes[x[1]].append(x);by_round[x[0]-1].append(x)
 for i,(rnum,count,m,made,v,d,t) in enumerate(steps):
  rr=by_round[i];assert i+1==rnum and count==len(rr) and count==len(set(x[1] for x in rr)) and m==sum(x[4]+1 for x in rr)<=30 and made==sum(x[3] for x in rr)
 matched=nt=0;rates=[];visible=[]
 for r in a['out']:
  j=r['lane'];assert r['id']==j and 1<len(r['ids'])<=256 and (r['ended']=='length' or (r['ended']=='eos' and r['ids'][-1]==tok.eos)) and r['chunk']==32 and r['cached_tokens']==ctx//32*32 and abs(r['prompt_tokens']-ctx)<=1
  pos=1;hist=[0]*4;acc=0;ms=0
  for rd,lane,end,keep,k in lanes[j]:
   assert pos+keep==end and 1<=keep<=k+1 and 0<=k<=K
   pos=end;hist[k]+=1;acc+=keep-1
   ms+=sum(steps[rd-1][4:6])
  assert pos==len(r["ids"]) and hist==r['k_hist'] and acc==r['accepted']
  errs.append(abs(ms-r['decode_ms']))
  assert errs[-1]<.001,errs[-1]
  rates.append((pos-1)*1e3/ms);body=r['ids'][:-1] if r['ids'][-1]==tok.eos else r['ids'];nt+=len(body)
  if body[0]==tok.special['[THINK]']:
   ix=tok.special['[/THINK]'];body=body[body.index(ix)+1:] if ix in body else []
  visible.append(len(body)*1e3/ms)
  if ctx==250007:matched+=sum(x==y for x,y in zip(gold[j],r['ids']))
 if ctx==250007 and (side&2)==0:assert matched==2560,matched
 raw=sum(len(r['ids']) for r in a['out']);assert raw==2560,(a['key'],raw)
 ids={r['id']:r['ids'] for r in a['out']}
 ref=want_ids(ctx,side,K,pol)
 if (side&2)==0:assert ids==ref,a['key']
 diffs=[(i,j) for i in ids for j,(x,y) in enumerate(zip(ids[i],ref[i])) if x!=y]
 if diffs:
  lane,first=diffs[0]
  source=[(rd,int(steps[rd-1][2])) for rd,j,end,keep,k in a['rows'] if lane==j and end-keep<=first<end]
  print('diffs',a['key'],len(diffs),diffs[:5],'round/M',source)
 if raw==2560:groups[a['key']].append([statistics.median(rates),min(rates),statistics.median(visible),2550/len(a['rows']),statistics.mean(row[5] for row in steps if row[1]==10),raw-len(diffs)])
 else:print('DISQUALIFIED LENGTH',nt)
 print(a['key'],'exactVsMatchedBaseline',raw-len(diffs),'nonEOS',nt,*[round(q,4) for q in (statistics.median(rates),min(rates),statistics.median(visible))],matched)
for k,vs in groups.items():
 print('replays',k,[round(statistics.median(col),6) for col in zip(*vs)])
for name,rr in enumerate(G):
 if not rr:continue
 if len(rr)==10:
  assert sorted(r['id'] for r in rr)==list(range(10))
  assert all(r['cached_tokens']==249984 and all(i in message(tok,r['ids'])['content'].lower() for i in ('conductor','70dc','74dc')) for r in rr)
 print(name,[(r['id'],sum(i in message(tok,r['ids'])['content'].lower() for i in ('conductor','70dc','74dc')),r['cached_tokens']) for r in rr])
print('rounds',n,'lane-steps',al,'worst elapsed error ms',max([0]+errs),'recall',len(R))
S=[json.loads(l) for l in open('sparse7.jsonl') if l.strip().endswith(']')];print(len(S),max(max(x[1]) for x in S),*[max(max(t[j] for t in x[2].values()) for x in S) for j in (0,1)])
walls=defaultdict(list);mismatches=defaultdict(list)
sequence=[]
for base in (0,2):
 sequence.extend((250007,base+s,2,5) for s in (0,4,5,1,1,5,4,0))
 sequence.extend((250007,base+1,k,0) for k in (1,2,2,1))
for ctx in (143479,8183):
 sequence.extend((ctx,1,k,5 if k==2 else 0) for k in (1,2,2,1))
 sequence.append((ctx,1,2,0))
assert [a['key'] for a in A]==sequence[:len(A)]
clocks=[];teachers=[];bc=[]
for l in open('sparse7.log'):
 f=l.split()
 if not f:continue
 if f[0]=='CLOCKS':
  side=int(f[1]);clocks.append(side)
 if l.startswith('ARM wall'):
  width=int(f[2].split('=')[1])
  assert 'paused=0.0' in f
  if width==10:continue
  walls[side,width].append(float(f[5].split('=')[1]))
  mismatches[side,width].append(int(f[7].split('=')[1]))
 if f[0]=='TEACH':teachers.append((Path(f[1]).name,int(f[3]),f[5],float(f[-1])))
 if f[0]=='BYTECHECK':bc.append(int(f[-1]))
 if f[0]=='FINISH':
  assert float(f[2])==0
  assert [a['key'] for a in A]==sequence
  assert len(G[1])==len(G[3])==10
  assert clocks==[0,4,5,1,2,6,7,3,3,7,6,2,1,5,4,0]
  assert bc==[0]*6 and teachers==[('teacher'+str(side),width,'638/640' if side==1 else '634/640',0) for side in (1,3) for width in (1,2,3)]
  assert max(max(x[1]) for x in S)<=30.2 and all(t[0]<88 and t[1]<71 for x in S for t in x[2].values())
for side in sorted(set(k[0] for k in walls)):
 if (side,20) in walls and (side,30) in walls:
  print('stage',side,*[round(statistics.mean(walls[side,i]),6) for i in [20,30]], 'savings',*[round(statistics.mean(walls[side&2,i])-statistics.mean(walls[side,i]),6) for i in [20,30]],'n',len(walls[side,30]),'diff',mismatches[side,20],mismatches[side,30])
  for i in [20,30]:assert all(x==((9 if i==20 else 18) if side&2 else 0) for x in mismatches[side,i])
print('teachers',teachers,'cross-width mismatches',bc)

profiles=defaultdict(list)
for l in open('sparse7.log'):
 f=l.split()
 if not f:continue
 if f[0]=='CLOCKS':side=int(f[1])
 if l.startswith('ARM profile'):width=int(f[2].split('=')[1])
 if f[0]=='profile' and f[3].split('/')[0] in ('vj_m5n_packed_score','vj_m5n_block_score','vj_m5n_attn_chunk_lanes','vj_m5n_full_chunk','vj_m5n_stacked_select'):
  key=f[3].split('/')[0];rank=int(f[2])
  allowed=['vj_m5n_stacked_select','vj_m5n_full_chunk' if (side&5) in (1,4) else 'vj_m5n_attn_chunk_lanes','vj_m5n_packed_score' if side&1 else 'vj_m5n_block_score']
  assert key in allowed,(side,key)
  profiles[side,width,rank,key].append((int(f[4]),float(f[6])/12000))
for (side,width,rank,key),v in profiles.items():
 if sum(t[0] for t in v)==96 and rank==0:print('profile',side,width,key,round(sum(t[1] for t in v),6))
if 'FINISH paused' in Path('sparse7.log').read_text():
 assert len(profiles)==8*2*3*3,len(profiles)
 assert all(sum(x[0] for x in v)==96 for v in profiles.values())

