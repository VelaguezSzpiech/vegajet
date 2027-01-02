"""Cross-check real loopback requests, client artifacts and independently logged engine IDs."""
import json,re,sys,statistics,collections
from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
def load(f):return json.loads(Path(f).read_text())
fixture=load(b/'pi-fixture/manifest.json')
def facts_code(n,i):return [x['code']for x in fixture['checkpoints'][str(n)]['lanes'][str(i+1)]['facts']]
def proof(profile,name,cs,require_growth=False):
 root=w/'proof'/profile/name
 requests=collections.Counter()
 job=(w/'logs'/(profile+'.log')).read_text(errors='replace')
 logged={}
 for l in job.splitlines():
  if 'NANO_METRICS 'in l:
   v=json.loads(l.split('NANO_METRICS ',1)[1]);assert v['id']not in logged;logged[v['id']]=v
 def record(file):
  raw=load(root/file)
  for v in raw['metrics']:
   requests[v['id']]+=1
   assert v==logged[v['id']],(v,logged[v['id']])
  return raw
 result=dict(profile=profile,run=name,all_facts=0,pi=[],facts=[],growth=None)
 for c in cs:
  n=249984 if c==4 else 1047552
  f=record(f'facts-{n}-{c}.json')
  assert f['clients']==c and f['prefix']==n
  assert len({q['lane']for q in f['metrics']})==c
  for x in f['extra']:
   assert x['ok'] and x['found']==facts_code(n,x['i']),x
   assert int(x['id'].removeprefix('nano-')) in [v['id']for v in f['metrics']]
  assert len(f['extra'])==c
  assert all(q['cached']>=n and q['finish']=='stop' and q['visible']for q in f['metrics'])
  result['all_facts']+=3*c
  result['facts'].append(dict(c=c,n=n,hits=3*c,cache_read_ms=[x['prefill_ms'] for x in f['metrics']],e2e_ms=round(1000*f['seconds'],1)))
  for turn in (1,2):
   stem=f'pi-{n}-{c}-{turn}'
   t=record(stem+'.json');a=t['metrics'];v=t['extra']
   assert t['clients']==c and t['prefix']==n
   assert c==len(a)==len(v)==len({r['lane']for r in a})
   assert max(r['sent_ns'] for r in a)<min(r['done_ns'] for r in a)
   assert all(x['generated']==256 and x['finish']=='length'and x['cached']>=n and 0<=x['visible']<=256 for x in a)
   files=list((root/f'barrier{n}-{c}-{turn}').iterdir())
   assert len(files)==c
   for f in files:
    d=load(f)
    assert d['roles']==(['system','user']if turn==1 else ['system','user','assistant','user'])
    assert d['profile']==profile and d['tokens']==256
    if profile!='fast':assert d['sourceTitle']=='Nano '+profile and d['fixtureTitle']=='Nano fast'
   for i,x in enumerate(v):
    assert x['i']==i and x['history'] and x['rc']in (0,1)
    if x['rc']:
     error=(root/f'{stem}-{i}.stderr').read_text()
     assert 'model reached its output token limit' in error,error[:150]
   result['pi'].append(dict(c=c,n=n,turn=turn,generated=c*256,visible=sum(q['visible']for q in a),
      fully_visible=sum(q['visible']==256 for q in a),thought_only=sum(q['visible']==0 for q in a),
      prefill_ms=[r['prefill_ms']for r in a],minimum_cached=min(r['cached']for r in a),
      min_lane=rnd(min(255000/r['decode_ms']for r in a)),decode_s=rnd(statistics.median(r['decode_ms']for r in a)/1000),
      wall_s=round(t['seconds'],3),max_decode_ms=max(q['decode_ms']for q in a),ids=[r['id']for r in a]))
  assert all((root/f'session{n}-{c}-{i}.jsonl').is_file()for i in range(c))
 if require_growth:
  g=record('growth.json');v=g['metrics'][0]
  assert g['extra'][0]['found']==facts_code(524288,0) and v['prompt']==524160 and v['cached']>=249984
  slices=[(int(u),int(n))for u,n in re.findall(r'prefill (\d+)/524160 at (\d+) ms',job)]
  durations=[(y[1]-x[1])/1000 for x,y in zip(slices,slices[1:]) if y[0]-x[0]==8192]
  assert durations
  start,finish=v['sent_ns']/1e9,v['done_ns']/1e9
  assert start<=slices[0][1]/1000<slices[-1][1]/1000<=finish
  # The last record is an incomplete 8192-slice, include measured time to response.
  last=finish-slices[-1][1]/1000
  gaps=[t for t in durations if t>15]
  steady=statistics.median([t for t in durations if t<=15])
  result['growth']=dict(hits=3,preloaded=v['cached'],prompt=v['prompt'],answer=v['generated'],request_wall_s=rnd(g['seconds']),
      prefill_s=rnd(v['prefill_ms']/1000),steady_8192s=steady,long_8192s=gaps,final_partial_s=rnd(last),queued_wall_s=rnd(finish-start),estimated_extra_s=rnd(finish-start-(v['prefill_ms']+v['decode_ms'])/1000))
 assert set(requests.values())=={1}
 result['request_count']=len(requests)
 result['finished']=json.loads((root/'log.jsonl').read_text().splitlines()[-1])['op']=='PASS'
 assert result['finished']
 (w/'proof'/f'{profile}-{name}-report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 print('PASS',profile,name,'facts',result['all_facts'],'Pi turns',sum(d['c']for d in result['pi']),'visible',sum(d['visible']for d in result['pi']),'generated',sum(d['generated']for d in result['pi']),'growth',result['growth'])
def rnd(x):return round(x,3)
if __name__=='__main__':proof(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3:])),sys.argv[1:3]==['fast','installed'])
