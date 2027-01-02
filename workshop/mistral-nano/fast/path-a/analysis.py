"""Analyse completed observations only. No engine control."""
from pathlib import Path
import sys,json,re,statistics as st,collections as cl
import os,hashlib,math,subprocess
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from fast_report import parse,stats,Tekken,TOKENIZER
from nano import answer_parts
w=Path(__file__).resolve().parent;b=w.parent
d=json.loads((w/'wave.json').read_text())
name=d['name'];bank=b/d['bank']
log=b/(name+'.log')
text=log.read_text()
a=parse(log);live='--live' in sys.argv
times=[];spec=[];labels=[]
for l in text.splitlines():
 if l.startswith('FAST_EXCHANGE '):trans=l.split()[1]
 if l.startswith('FAST_MASS '):mass=tuple(map(int,l.split()[1:]))
 if l.startswith('CONCISE '):scale=float(l.split()[1]);mask=int(l.split()[2])
 if l.startswith('FAST_LOW '):low=int(l.split()[1])
 if l.startswith('FAST_VARIANT '):
  _,role,arm,depth,flags=l.split()
  profile=arm.removesuffix('mix').removesuffix('on').removesuffix('off')
  assert (trans,*mass)==(*d['arms'][profile],0) and low==3523 and depth=='16384' and flags=='3938'
  assert (scale,mask)==((.85,1) if arm.endswith('mix') else (.85,0) if arm.endswith('on') else (0,0))
 if l.startswith('FAST_ARM '):
  times.append({});spec.append((profile,scale,mask));labels.append(arm)
 if l.startswith('ANSWER '):
  _,i,first,wall=l.split()
  times[-1][int(i)]=(float(first),float(wall))
tok=Tekken(TOKENIZER);manifest=json.loads((b/'pi-fixture/manifest.json').read_text())
fixed=cl.defaultdict(list); raw={};tdata={}; mix={}; results=[]; answer={};replay=cl.Counter();reports=cl.Counter();direct=[]
problems=[];caps={};matched=0
def compare(key,t,u):
 if t!=u:
    problems.append(("mismatch",key,next((i for i,(l,r) in enumerate(zip(t,u)) if l!=r),min(len(t),len(u)))))
 else: replay[key[0]]+=len(t)
for i,r in enumerate(a):
 profile,scale,mask=spec[i]
 key=(profile,r['stop'],r['c'],r['name'])
 if r['op']=='verify':
  if 'ms' in r:fixed[r['m'],scale].append((r['ms'],r['span'],r['median_ms'],r['pause']))
  continue
 if r['op'] not in ['answer','decode','recall']:continue
 if 'total' not in r and live:continue
 assert 'total' in r and r['c']==len(r['results'])==len(r['wall'])==len(times[i]),(i,r['op'])
 assert len(set(q['lane'] for q in r['results'].values()))==r['c']
 if r['op'] in ('decode','recall'):
  sc=stats(r,tok,manifest)
  if r['op']=='decode' and r['m']:direct.append((key,sc))
  if r['op']=='recall':
    for v in sc:
      reports[(profile,r['stop'],bool(r['m']))]+=v['correct']
      if v['correct']!=3:problems.append(('recall',key,v['i'],v['found'],v['expected']))
 for j,q in r['results'].items():
    k=key+(scale,mask,j)
    ids=q['ids']; assert ids and all(0<=x<262144 for x in ids)
    assert q['cached_tokens']==r['stop'] and sum(q['steps_by_rows'])+q['accepted']==len(ids)-1
    if not r['m']:raw[k]=ids
    else:compare(k,raw[k],ids)
    if r['op']!='answer':continue
    hidden,body=answer_parts(tok,ids)
    wall=r['wall'][j][0]
    first,total=times[i][j]
    steps=sum(q['steps_by_rows'])
    assert steps and 0<=first<=total and wall>0
    if mask and not r['m']:assert ids==raw[key+((0 if j==0 else .85),0,j)]
    if not r['m'] or mask:continue
    v=tok.decode(body)
    ended=q['ended']
    if ended!='eos':
        assert ended=='length' and len(ids)==r['n']
        caps[k]=(len(hidden),len(body),first,total)
    elif not v.strip():problems.append(('empty',k,ended,len(ids),len(body)))
    if not (first<=total and bool(first)==bool(body)):problems.append(('bad TTA',k,first,total))
    tdata[k]=[len(hidden),len(body),first,total,len(ids),1000*len(body)/total,1000*(len(ids)-1)/wall,steps]
    answer['-'.join(map(str,k))]=v
group=cl.defaultdict(list)
for k,base in tdata.items():
 if k[4]!=0:continue
 pair=tdata.get(k[:4]+(.85,0,k[-1]))
 if pair:
  matched+=1
  if k not in caps and k[:4]+(.85,0,k[-1]) not in caps:
    group[k[:3]].append((base,pair,k[3],k[-1]))
def delta(a,b):
 return 100*(b/a-1) if a else float('nan')
def row(l):
 mean=lambda side,i:st.mean(k[side][i] for k in l)
 vals=[(mean(0,i),mean(1,i)) for i in [0,1,2,3,5,6]]
 return ' | '.join(f'{a:.1f} → {b:.1f} ({delta(a,b):+.1f}%)' if a else f'{a:.1f} → {b:.1f}' for a,b in vals)
lines=['# Native low-effort English coding and edit prompts','', 'MEASURED. Arithmetic mean per response over matched pairs reaching EOS in both arms. Every capped request is listed below, including zero visible outputs. First visible and completion include the whole cached cohort prefill. Throughput over all generated IDs excludes the first ID. Rates that include thoughts are distinct from visible rates.','',
'Profile | Prefix | C | Prompts | Thought IDs | Visible IDs | First visible ms | Complete ms | Visible/s | All generated/s',
'---|---:|---:|---:|---|---|---|---|---|---']
for (p,s,c),g in group.items():lines.append(f'{p} | {s} | {c} | {len(g)} | '+row(g))
lines.append("")
lines.append("Capped requests (not paired as complete answers)")
for k,vs in caps.items():lines.append(f"- {k} thought/visible {vs[0]}/{vs[1]}, first-visible {vs[2] or 'unreached'} ms, wall {vs[3]} ms")
print('\n'.join(lines[6:]))
print('Total pairs',matched,'complete pairs',sum(map(len,group.values())),'caps',len(caps))
print('ARMS',len(a),'raw parity',dict(replay),'direct',len(direct),'recall',dict(reports),'problems',problems[:12])
for m in sorted(set(m for m,s in fixed)):
 if len(fixed[m,0])==len(fixed[m,.85])==2:
    item=lambda s,i:st.mean(v[i] for v in fixed[m,s])
    x=item(0,0);y=item(.85,0)
    print(f'M{m} {x:.4f} -> {y:.4f}ms {delta(x,y):+.2f}%  device span {item(0,1):.4f}->{item(.85,1):.4f}')
if live:raise SystemExit
assert len(a)==89 and len(direct)==6 and matched==20
assert set(reports.values())=={6,12} and len(reports)==12
assert all(x[3]==0 for values in fixed.values() for x in values)
assert text.count('thermal pause_ms=')==text.count('TURN_READY ')>0
assert all(float(t)==0 for t in re.findall('thermal pause_ms=([.0-9]+)',text))
assert all(int(l.split()[2])<=118 for l in text.splitlines() if l.startswith('TURN_READY'))
assert '0 errors' in text and 'SAME_WIDTH_ERROR' not in text and 'RAW_REPLAY_ERROR' not in text
for s in ('fast','turbo','max'):
 g=[v for (p,n,c),lst in group.items() if p==s for v in lst]
 for i in [0,2,3]:
  if sum(v[1][i] for v in g)>=sum(v[0][i] for v in g):problems.append(('latency',s,i))
(w/'TTA.md').write_text('\n'.join(lines)+'\n')
(w/'visible.json').write_text(json.dumps(answer,indent=2))
(w/'timing.json').write_text(json.dumps(dict(records=list(tdata.items()),direct=direct,fixed=list(fixed.items()),
    replay=replay,recall=list(reports.items()),caps=list(caps.items()),issues=problems),indent=2))
for cmd,p in [(['ras-check'],'post.ras'),(['joint/final-health','path-a'],'health.log')]:
 with (w/p).open('w') as f:subprocess.run(['python3','-IB',*cmd],cwd=b,stdout=f,check=True)
print((w/'health.log').read_text())
tele=[json.loads(line) for line in (b/(name+'.jsonl')).read_text().splitlines()]
v=[float(l.split()[1])for l in (b/(name+'.jsonl.vr')).read_text().splitlines()]
assert max(v)<126 and max(max(t[1]) for t in tele)<=30.2 and max(z[1] for t in tele for z in t[2].values())<=71
for k,v in caps.items():
 if k[4]==0 and k[3]=='think-batch' and k[2]==4 and k[-1]==3:
    print('capped base edit',k[1],v,'on',tdata[k[:4]+(.85,0,k[-1])][:4])
for sel in [['fast'],['turbo'],['max'],['fast','turbo','max']]:
 pairs=[v for (p,n,c),lst in group.items() if p in sel for v in lst]
 print('AGGREGATE',len(pairs),sel,row(pairs))
print('Quality')
from teacher_gate import trace
import numpy as np
for label,ref in [('fast','jointPathB-m8'),('turbo','jointPathB-i8-m8'),('max','jointPathC-tail10-m8')]:
 def load(f):return trace(b/'bench'/f'249984-{f}.f32',4)
 x,y=load(ref),load(name+'-'+label+'-m8')
 count=sum(np.array_equal(x[0][i].view('u4'),y[0][j].view('u4')) for i,j in zip(x[1],y[1],strict=True))
 print(label,count,'/640 ordered full vocabulary rows identical')
 assert count==640
print('CHECKS',problems if problems else 'PASS')
