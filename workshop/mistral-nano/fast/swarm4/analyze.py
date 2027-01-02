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
def control(t):return t['op'],t['label'],t['arm'],t['prefix'],t['c'],t['scale']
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
   assert list(map(int,l.split()[1:]))==[79,173] and len(turns)==173
 if not live:
  assert not t and len(turns)==173
  assert Path('live.log').read_text().splitlines().count('S4_COMPLETE 79 173')==1
  expected=[];prefix=249984
  for line in open('live.plan'):
   if line.startswith('short'):prefix=8160;continue
   if line.startswith('variant'):_,trial,a=line.split();continue
   _,op,label,c,k,n,sc=line.split()
   expected.append([trial,a,op,label,prefix,int(c),int(k),int(n),float(sc)])
  assert expected==[[x[k]for k in ('trial','arm','op','label','prefix','c','k','n','scale')]for x in turns]
parse()
import integrity
proof=integrity.validate(turns,live)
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
   errors.append([t['arm'],t['i'],u['i'],q['id'],z,x[z:z+3],y[z:z+3]])
  else:replay[t['arm']]+=len(x)
  checked[t['arm']]+=len(y)
for t in turns:
 if t['op']=='recall':
  key=t['arm'],t['c'],t['k'],t['scale']
  hits=sum(sum(q['recall']) for q in t['responses'])
  recalled[key]=hits
 if t['k'] and control(t)in raw:
  paircmp(t,raw[control(t)])
 if t['op']=='direct' and not t['all256']:bad.append(['short',t['arm'],t['i'],[(q['id'],q['tokens'],q['visible'])for q in t['responses'] if q['visible']!=256]])
 if t['op']=='direct' and t['k']:coverage[t['arm'],t['prefix'],t['c'],t['label']]=t
print('completed',len(turns),'anomalies',len(bad),bad[:8])
print('facts',recalled)
print('parity',dict(replay),dict(checked),len(errors),errors[:5])
for t in turns:
 if t['op']=='native':print(t['trial'],t['arm'],t['c'],'native',t['device'],t['tps'],t['tokens'],t['visible'])
 if t['op']=='step':print(t['arm'],'step',t['k'],t['step'])
if live:raise SystemExit
save('turns.json',turns)
save('parity.json',dict(errors=errors,other=bad,exact=dict(replay),checked=dict(checked),covered_cases=[dict(arm=t['arm'],op=t['op'],label=t['label'],prefix=t['prefix'],c=t['c'],scale=t['scale'],raw_turn=t['i'],tokens=sum(q['tokens']for q in t['responses']))for t in raw.values()],cross_width=proof,recall=[[list(k),v] for k,v in recalled.items()]))
groups=collections.defaultdict(list);caps=[];sla={};pairs={}
for t in turns:
 if t['op']=='answer' and t['k']:pairs[control(t)]=t
for k,t in pairs.items():
 if k[-1]:continue
 u=pairs[k[:-1]+(.85,)]
 for x,y in zip(t['responses'],u['responses'],strict=True):
  assert x['id']==y['id']
  key=t['arm'],t['prefix'],t['c']
  if any(q['ended']!='eos' or not q['text'].strip() for q in (x,y)):
   caps.append([*key,x['id'],x['ended'],x['visible'],y['ended'],y['visible']])
  else:groups[key].append((x,y))
def delta(g):
 return {name:[means(pair[i][name] for pair in g) for i in (0,1)]for name in ('hidden','visible','first','full','effective','tps')}
for key,g in groups.items():sla[key]=dict(pairs=len(g),**delta(g))
save('times.json',dict(matches=[[list(k),v]for k,v in sla.items()],caps=caps))
for k,v in sla.items():print('TTA',k,v['pairs'],v['full'],v['effective'])
print('caps',len(caps),caps[:3])
from quality import analyze
qu=analyze()
decisions={}
for a in ('base','turbo0','q8','turbo','max'):
 limits={'base':(638,.001),'turbo0':(634,.003),'q8':(638,.001),'turbo':(634,.003),'max':(0,.012)}
 hits,kl=limits[a]
 z=qu[a]
 is_control=a in ('base','turbo0')
 tier=integrity.tiers
 widths=z.get('widths',{})
 assert set(widths)==(set()if is_control else {20,30})
 expected={(a,p,c,n) for p in ([249984] if a=='turbo0' else [249984,8160]) for c in (8,10)for n in ('prose','code','edit')}
 assert expected=={k for k in coverage if k[0]==a}
 ok=dict(hardware=hw['ok'],teacher=z['hits']>=hits and z['kl']<=kl and all(k[1]>=hits and k[2]<=kl for k in widths.values()),
         visible_250k=all(coverage[k]['all256']for k in expected if k[1]==249984))
 extra={}
 if is_control:ok['golden']=z['reproduces']
 else:
  ctrl='base' if a=='q8' else 'turbo0'
  ok['reference']=decisions[ctrl]['eligible']
  ok['recall']=all(recalled[a,c,2,sc]==3*c for c in (8,10)for sc in (0,.85)) and all(q['facts_exact']for t in turns if t['op']=='recall'and t['arm']==a for q in t['responses'])
  ok['widths']=all(k[0]for k in widths.values())
  scope='self_max_direct_recall_and_active_english'if a=='max'else 'self_direct_prose_c10_only'
  ok[scope]=bool(checked[a] and replay[a]==checked[a])
  extra['raw_checked']=dict(cases=[t['i']for t in raw.values()if t['arm']==a],tokens=checked[a],exact=replay[a])
  if a=='max':
   ok['raw_recall']=all(recalled[a,10,0,sc]==30 for sc in (0,.85)) and proof['eight_vs_ten_raw']
   ok['all_raw']=all(control(u)in raw for u in turns if u['arm']=='max' and u['k'] and (u['op']=='direct' or u['op']=='answer' and u['scale'] or u['op']=='recall' and u['c']==10))
  extra['concise']={}
  for p in (8160,249984):
   for c in (8,10):
    k=(a,p,c); cohort=f'{p}-C{c}'
    g=groups[k]
    offs=pairs['answer','think_mix',a,p,c,0]['responses']
    ons=pairs['answer','think_mix',a,p,c,.85]['responses']
    assert len(offs)==len(ons)==c
    def complete(q):return q['ended']=='eos'and bool(q['text'].strip())
    num0,num1=[sum(map(complete,rs))for rs in (offs,ons)]
    incl=delta(list(zip(offs,ons)))
    s=delta(g) if g else None
    extra['concise'][cohort]=dict(complete_0=num0,complete_85=num1,all=incl,paired=s,pairs=len(g))
    regress=[x['id']for x,y in zip(offs,ons)if complete(x) and not complete(y)]
    extra['concise'][cohort].update(regressed=regress,capped_0=c-num0,capped_85=c-num1)
    win=bool(s and not regress and len(g)==c and num0==num1==c and s['hidden'][0]>s['hidden'][1] and s['effective'][1]>s['effective'][0] and s['full'][0]>s['full'][1]
          and incl['hidden'][0]>incl['hidden'][1] and incl['effective'][1]>incl['effective'][0] and incl['full'][0]>incl['full'][1])
    extra['concise'][cohort]['all_pairs_fast_and_complete']=win
    if p==249984:ok['concise_'+cohort]=win
    if p==249984 or ctrl=='base':
     old,new=[integrity.rates(coverage,turns,tier_name,c,p) for tier_name in (ctrl,a)]
     extra[cohort]=dict(control=old,candidate=new)
     if p==249984:
      ok['speed_'+cohort]=bool(old['harmonic']and new['harmonic']and new['harmonic']>old['harmonic'])
      if a!='max':
       ok['native_'+cohort]=old['native_complete']and new['native_complete']and all(x>y for x,y in zip(new['native_wall'],old['native_wall']))
    else:extra[cohort]=dict(comparison='8K is supplemental. No golden Turbo rate measured.')
 decisions[a]=dict(eligible=all(ok.values()) and not any(b[0]=='cache'for b in bad),checks=ok,**extra)
 print('gate',a,ok)
save('promotion.json',decisions)
print('STAGED FAMILY',all(x['eligible']for x in decisions.values()),'no automatic install')
