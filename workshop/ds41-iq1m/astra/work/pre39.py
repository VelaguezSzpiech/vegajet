import json,subprocess,pathlib,collections
G=pathlib.Path('../../gate/math_engine/iron-rule').resolve(); M='ds41_iq1m_tp3';p=pathlib.Path('../src/proofs/iq-prefill-order');p.mkdir(exist_ok=True)
for name in ['code','prose']:
 d=pathlib.Path('../../main/work/t26/split26/test-'+name)
 a=json.load(open(d/'after.json'));hot=list(map(set,a['placement']));raw=a['routes'];assert len(raw)==1200
 b=json.loads(subprocess.check_output([G,'ram-replay','--model',M,'--trace',d/'after.json','--context-tokens','1048576'])); assert b['ok']
 lru=collections.OrderedDict();cold=resident=peak=miss=0
 for j in range(0,len(raw),64):
  for l in range(40):
   ids=list(dict.fromkeys(i for t in raw[j:j+64] for i in t[l]))
   peak=max(peak,len(set(ids)-hot[l]))
   for e in ids:
    if e in hot[l]:resident+=1; continue
    cold+=1
    if (l,e) not in lru:
     miss+=1
     if len(lru)==36:lru.popitem(last=False)
     lru[l,e]=True
    else:lru.move_to_end((l,e))
 print(name,b['miss_rate'],resident,cold,peak,miss,miss/288000)
 if name!='prose':continue
 assert peak<=36 and cold==miss
 def write(n,v):(p/n).write_text(json.dumps(v,indent=2)+'\n')
 ref='Refute if layer order yields more than '+str(miss)+' copies on test-prose with 36 slots, wrong task, altered route order in output, or slower prefill.'
 source='t26/long26 test-prose, use.place; after.json ram-replay full context and 64-row layer unions in PROOF.md'
 prop=dict(id=p.name,before=dict(miss_rate=b['miss_rate']),after=dict(miss_rate=miss/288000),evidence=dict(miss_rate=dict(label='DERIVED',source=source)),refuted_if=ref)
 write('p.json',prop);args=['ram-prove','--model',M,'--proposal','p.json'];v=json.loads(subprocess.check_output([G]+args,cwd=p));print(v['baseline_us'],v['forecast_us'])
 write('proof.json',dict(claim='Prefill route order in isolation per input row with unchanged M1 compute: no claim for batched matrix throughput',baseline_us=v['baseline_us'],forecast_us=v['forecast_us'],inputs=[dict(name='base miss per lookup',value=b['miss_rate'],label='DERIVED',source=source),dict(name='copies for 1200 input tokens',value=miss,label='DERIVED',source=source)],iron_rule=[args],refuted_if=ref))
