"""Measure resident staged swarm output without counting reasoning as visible."""
import os,sys,statistics as st,math,json,re,collections
from pathlib import Path
w=Path(__file__).absolute().parent
os.chdir(w)
sys.path[:0]=[str(w),'/srv/dev/projects/m5n-fast/tools/m5n']
from nano import Tekken,TOKENIZER,answer_parts
live='--live'in sys.argv
tok=Tekken(TOKENIZER)
means=st.mean;med=st.median
turns=[];t=None;cool=[];raw={};bad=[];hist={}
def save(f,x):
 Path(f).write_text(json.dumps(x,indent=2,allow_nan=False))
def control(t):return t['op'],t['label'],t['prefix'],t['c'],t['scale']
def parse():
 global t
 for l in open('live.log'):
  if l.startswith('S4_COOL '):
   _,v0,v,ms=l.split()
   cool.append([int(v0),int(v),float(ms)])
  if l.startswith('S4_ARM '):
   _,idx,trial,a,op,label,prefix,c,k,n,scale=l.split()
   assert int(idx)==len(turns) and not t
   t=dict(i=int(idx),trial=trial,arm=a,op=op,label=label,prefix=int(prefix),c=int(c),k=int(k),n=int(n),scale=float(scale),cool=cool[-1],responses=[])
   ans={};wall={}
  elif l.startswith('S4_STEP '):
   _,m,num,flags,ms,dense=l.split()
   assert int(m)==t['k'] and int(num)==t['n'] and (flags=='1')==(t['op']=='tags')
   t.update(step=float(ms),dense=int(dense))
  elif l.startswith('ANSWER '):
   _,i,first,full=l.split();ans[int(i)]=(float(first),float(full))
  elif l.startswith('WALL '):
   _,i,ms,ver,launch,append=l.split();wall[int(i)]=list(map(float,[ms,ver,launch,append]))
  elif l.startswith('VJ_M5N_RESULT '):
   row=json.loads(l.split(' ',1)[1]);i=int(row['id'])
   first,full=ans[i];ms,ver,launch,append=wall[i]
   ids=row['ids'];rounds=sum(row['steps_by_rows'])
   assert len(ids)>0 and min(ids)>=0 and max(ids)<262144
   assert 0<=first<=full and ms>0 and rounds>0
   assert rounds+row['accepted']==len(ids)-1,(t['i'],i,rounds,row['accepted'],len(ids))
   if row['cached_tokens']!=t['prefix']:bad.append(['cache',t['i'],i,row['cached_tokens']])
   h,v=answer_parts(tok,ids)
   visible=tok.decode(v)
   row.update(first=first,full=full,wall=ms,rounds=rounds,hidden=len(h),visible=len(v),tokens=len(ids),
        tp_round=(len(ids)-1)/rounds,verify=ver/rounds,draft=(launch+append)/rounds,host=(ms-ver-launch-append)/rounds,
        tps=1000*(len(ids)-1)/ms,device=1000*(len(ids)-1)/row['decode_ms'],vtps=1000*(len(v)-int(ids[0] not in [tok.special['[THINK]'],tok.eos]))/ms,
        effective=1000*len(v)/full,text=visible)
   if t['op']=='recall':
    row['recall']=[term in visible.lower() for term in ('conductor','70dc','74dc')]
   t['responses'].append(row)
  elif l.startswith('S4_DONE '):
   _,idx,ms,pause,vr=l.split()
   assert t['i']==int(idx)
   t.update(duration=float(ms),pause=float(pause),vr=int(vr))
   if t['op'] in ('native','recall','direct','answer'):
    r=t['responses'];r.sort(key=lambda q:q['id'])
    assert [q['id']for q in r]==list(range(t['c'])) and len({q['lane']for q in r})==t['c']
    for k in ('tokens','hidden','visible','tp_round','draft','verify','host','vtps','tps','device','wall','first','full','effective','prefill_ms','rounds'):
     t[k]=med(q[k]for q in r)
    t['min']=min(q['vtps']for q in r)
    t['all256']=all(q['visible']==256 and q['tokens']==256 for q in r)
    if t['k']==0:
     assert control(t) not in raw
     raw[control(t)]=t
   turns.append(t)
   t=None
  elif l.startswith('S4_COMPLETE '):
   assert list(map(int,l.split()[1:]))==[3,43] and len(turns)==43
 if not live:
  assert not t and len(turns)==43
  assert Path('live.log').read_text().splitlines().count('S4_COMPLETE 3 43')==1
  expected=[];prefix=249984
  for line in open('pair.plan'):
   if line.startswith('short'):prefix=8160;continue
   if line.startswith('variant'):_,trial,a=line.split();continue
   _,op,label,c,k,n,sc=line.split()
   expected.append([trial,a,op,label,prefix,int(c),int(k),int(n),float(sc)])
  assert expected==[[x[k]for k in ('trial','arm','op','label','prefix','c','k','n','scale')]for x in turns]
parse()
import integrity
def health():
 h=list(map(json.loads,open('health.jsonl')))
 p=[[max(x[1][r]for x in h),*[max(x[2][b][i]for x in h)for i in [0,1]]] for r,b in enumerate(('0c','45','48'))]
 data=dict(cards=p,vr=max(int(l.split()[1])for l in open('health.jsonl.vr')),samples=len(h),
         paused_ms=sum(t['pause']for t in turns),cool_ms=sum(x[-1]for x in cool),
         pre_vr=max([x[1]for x in cool]+[0]),elapsed=h[-1][0]-h[0][0])
 if not live:
  data['release']=re.findall(r'cards released in (\d+) ms: (\d+) queues, (\d+) blocks, (\d+) errors',Path('live.log').read_text())
  data['ras']=all(integrity.ras(n)for n in ('pre.ras','post.ras'))
  data['ok']=bool(data['ras'] and data['release'] and data['release'][-1][1]=='3' and data['release'][-1][-1]=='0' and not data['paused_ms'] and data['pre_vr']<=118 and data['vr']<126 and all(v<=30.2 and j<=88 and m<=71 for v,j,m in p))
  integrity.check_health(data,turns)
  save('health.json',data)
 print('health',data)
 return data
hw=health()
replay=collections.Counter();errors=[];recalled={};coverage={};checked=collections.Counter()
def paircmp(t,u):
 assert control(t)==control(u)
 for q,r in zip(t['responses'],u['responses'],strict=True):
  assert q['id']==r['id'] and q['prompt_tokens']==r['prompt_tokens']
  x,y=q['ids'],r['ids']
  if x!=y:
   z=next((i for i,(l,r) in enumerate(zip(x,y))if l!=r),min(len(x),len(y)))
   errors.append([t['trial'],t['i'],u['i'],q['id'],z,x[z:z+3],y[z:z+3]])
  else:replay[t['trial']]+=len(x)
  checked[t['trial']]+=len(y)
full=True;facts=True;matches=[];coverage={};caps=[]
for t in turns:
  a,p,c,n,k,sc,op,label=[t[x]for x in ('trial','prefix','c','n','k','scale','op','label')]
  assert a in ('first','test','last') and t['arm']==('cand' if a=='test' else 'base') and p==249984 and c in (1,10)
  if op=='teacher':continue
  assert op in ('direct','answer','recall')
  for q in t['responses']:
   i=q['id']
   required=p+(w/'inputs'/f'{label}.{i}.ids').stat().st_size//4
   assert required==q['prompt_tokens'] and q['cached_tokens']==p and required+n<=250880
   assert 0<=q['lane']<10 and q['lanes']==10 and q['chunk']==32 and q['spec']==('mtp' if k else 'off')
   assert 0<len(q['ids'])<=n and q['ended']==('eos' if q['ids'][-1]==2 else 'length')
   if q['ended']=='length':assert len(q['ids'])==n
   assert all(math.isfinite(q[j]) and q[j]>=0 for j in ('first','full','decode_ms','wall','draft','verify','tp_round'))
   assert abs(q['decode_ms']-(q['verify']+q['draft'])*q['rounds'])<=.15, (t['i'],i)
   if op=='recall':
    q['facts_exact']=q['ended']=='eos' and q['text'].lower().split()==['conductor','70dc','74dc']
   if op=='answer':
    assert q['first']<=q['full'] and bool(q['visible'])==bool(q['first']),(t['i'],i,'first')
   if k:assert q['draft_screen']==1
   if op=='answer' and (not q['text'].strip() or q['ended']!='eos'):caps.append([t['i'],q['id']])
  if op=='recall':
    hits=sum(sum(q['recall']) for q in t['responses'])
    recalled[f"{a}-{k}-{c}-{sc}"]=[hits,3*c]
    facts &= hits==3*c and all(q['facts_exact'] for q in t['responses'])
  if k:
    paircmp(t,raw[control(t)])
    if op=='direct':
      coverage[label,a]=t
  if op=='direct':
    full &= t['all256'] and all(q['ended']=='length' and not q['hidden'] for q in t['responses'])
print('facts',facts,len(recalled),'full',full, 'checked',checked,'errors',errors[:3],bad[:4],flush=True)
if live:sys.exit(0)
assert len(recalled)==16 and len(coverage)==12 and len(raw)==10
save('turns.json',turns)
screens=re.findall('^S5_SCREEN (.*)$',Path('live.log').read_text(),re.M)
b,q=Path('readout-test.log').read_text().splitlines()[:2]
assert screens==['0 763 '+b,'1 763 '+q,'0 763 '+b],screens
import numpy as np
from teacher_gate import trace
fp=Path('/srv/ai/work/nano-fast')
x,ix=trace(fp/'swarm4/run1/baseW1.f32')
assert len(ix)==640
def compare(name):
 y,iy=trace(fp/'spec5/pair'/(name+'W1.f32'))
 assert len(iy)==len(ix)
 return sum(int((x[ix[i:i+8]].view('u4')==y[iy[i:i+8]].view('u4')).all(axis=-1).sum()) for i in range(0,len(ix),8))
ordered={s:compare(s) for s in ('first','test','last')}
assert len(checked)==3 and min(checked.values())>=22*256
ok=bool(not bad and not errors and replay==checked and min(ordered.values())==640 and facts and hw['ok'] and full)
speed={}
for label in ['prose1','code1','prose10','code10']:
 rates={}
 for field in ('vtps','min','tp_round','draft','verify','host'):
  rates[field]=[coverage[label,a][field]for a in ('first','test','last')]
 for field in ('vtps','min'):
  rates[field+'_pct']=100*(2*rates[field][1]/(rates[field][0]+rates[field][2])-1)
 speed[label]=rates
pass_speed=all(rec['vtps_pct']>=5 and rec['min_pct']>=5 for rec in speed.values())
report=dict(arms=screens,ordered=ordered,exact=dict(replay),checked=dict(checked),errors=errors,other=bad,answer_caps=caps,
            facts=recalled,facts_ok=facts,full256=full,hardware=hw,eligible=ok,performance=speed,speed_ok=pass_speed,decision='KEEP'if ok and pass_speed else 'DROP')
save('decision.json',report)
print(ordered,report['decision'],{l:round(v['vtps_pct'],3) for l,v in speed.items()})
