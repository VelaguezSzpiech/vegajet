"""Narrowly scoped, fail-closed admission for the measured 250K swarm trial."""
import ast,collections,json,math,re,struct,statistics,hashlib
from pathlib import Path
w=Path(__file__).absolute().parent
r=w.parent.parent/'release/work'
tiers=('q8','turbo','max')
arms=(*tiers,'base','turbo0')
def validate(turns,partial):
 sizes=[]
 with (r/'production/fixture/private.bin').open('rb') as f:
  for i in range(10):
   n=struct.unpack('<I',f.read(4))[0];sizes.append(n);f.seek(n*4,1)
  assert not f.read(1)
 assert len((w/'batch/truth.i32').read_bytes())==640*4
 native={};ids={}
 for t in turns:
  a,p,c,n,k,sc,op,label=[t[x]for x in ('arm','prefix','c','n','k','scale','op','label')]
  assert a in arms and p in (249984,8160) and c in (8,10)
  assert sc==0 or (sc==.85 and op in ('recall','answer') and a in tiers)
  if op not in ('native','direct','answer','recall'):continue
  assert n==dict(direct=256,native=256,answer=732,recall=844)[op]
  if op=='native':
   key=(a,c)
   current=[q['ids'] for q in t['responses']]
   if key in native:
    assert t['trial']=='repeat'
    t['same_as_first']=current==native[key]
   else:
    assert t['trial']=='quality'
    native[key]=current
  for q in t['responses']:
   i=q['id']
   required=sizes[i] if op=='native' else p+(w/'inputs'/f'{label}.{i}.ids').stat().st_size//4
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
  key=(a,op,label,c,k,p,sc)
  if op!='native':
   assert key not in ids
   ids[key]=[x['ids']for x in t['responses']]
 if partial:return
 # Every scheduled raw case is obligatory. Match every prefix, ID and workload.
 keys={(a,op,label,c,p,sc)for a,op,label,c,k,p,sc in ids if k==0}
 required={('max','direct',label,c,p,0)for label in ('prose','code','edit')for c in (8,10)for p in (8160,249984)}
 required|={(a,'direct','prose',10,p,0) for a in ('q8','turbo')for p in (8160,249984)}
 required|={('max','recall','facts',10,249984,sc) for sc in (0,.85)}
 required|={('max','answer','think_mix',c,p,.85)for c in (8,10)for p in (8160,249984)}
 assert keys==required,(keys^required)
 for a,op,label,c,p,sc in required:
  assert (a,op,label,c,2,p,sc)in ids
 return dict(eight_vs_ten_raw=all(ids['max','recall','facts',8,2,249984,sc]==ids['max','recall','facts',10,0,249984,sc][:8]for sc in (0,.85)),raw_turns=len(required))
def ras(n):
 rows=(w/n).read_text().splitlines();seen=set()
 for l in rows[1:]:
  bus,name,d=l.split(' ',2);v=ast.literal_eval(d)
  if v.get('ue')!=0 or v.get('de',0)!=0 or (name=='umc_err_count' and 'de' not in v):return False
  seen.add((bus,name))
 return seen=={(b,x+'_err_count')for b in ('0c','45','48') for x in ('gfx','hdp','mmhub','pcie_bif','sdma','umc')}
def check_health(hw,turns):
 text=(w/'live.log').read_text()
 receipt=ast.literal_eval(next(l.split(' ',1)[1]for l in (w/'server.out').open()if l.startswith('GRANT ')))
 pauses=list(map(float,re.findall(r'^thermal pause_ms=([0-9.]+)',text,re.M)))
 num=sum(bool(t['responses'])for t in turns)
 queue=json.loads((w/'post.queue').read_text())
 hw.update(pauses=len(pauses),queue_clear=queue.get('mode')=='managed' and not queue.get('jobs') and queue.get('queue_clear_cards')==[0,1,2],receipt=receipt)
 pre,post=[float((w/n).read_text().splitlines()[0])for n in ('pre.ras','post.ras')]
 samples=[json.loads(l)for l in (w/'health.jsonl').open()]
 VR=[tuple(map(float,l.split()))for l in (w/'health.jsonl.vr').read_text().splitlines()]
 # Every sample has a matched measurement within the monitor polling interval.
 clocks=bool(len(VR)==len(samples) and pre<=VR[0][0]<=samples[0][0]<samples[-1][0]<=post and
             all(0<v<122 and 0<=s[0]-stamp<=2 for (stamp,v),s in zip(VR,samples)) and
             all(0<y[0]-x[0]<=4 for x,y in zip(samples,samples[1:])))
 hw['ok']=(hw['ok'] and clocks and 0<hw['vr']<122 and hw['queue_clear'] and receipt['cards']==[0,1,2] and receipt['power_cap']==175 and receipt['mclk_mhz']==1140
     and len(pauses)==num and all(x==0 for x in pauses) and all(t['vr']<122 and t['cool'][1]<=(116 if t['op']in ('answer','recall') or not t['k'] else 118) for t in turns)
     and len(hw['release'])==1 and int(hw['release'][0][2])>0 and hw['samples']>=int(hw['elapsed']/2) and 'S4_COMPLETE 79 173' in text)
def rates(coverage,turns,a,c,p):
 raw=[coverage[a,p,c,n] for n in ('prose','code','edit')]
 v=[t['vtps'] if t['all256'] else 0 for t in raw]
 native=[t for t in turns if t['arm']==a and t['op']=='native' and t['c']==c]
 assert len(native)==2
 ok=all(len(q['ids'])==256 and q['ended']=='length' for t in native for q in t['responses'])
 return dict(visible=v,harmonic=statistics.harmonic_mean(v) if min(v)>0 else None,native_complete=ok,
             native_wall=[t['tps']for t in native] if ok else [],native_device=[t['device']for t in native] if ok else [],
             repeat_equal=native[1]['same_as_first'])
