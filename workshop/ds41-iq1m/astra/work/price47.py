import json,torch,pathlib,subprocess
D=pathlib.Path('../../main/work/t26/split26'); W=pathlib.Path('/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2/data')
a=torch.load(W/'accept_gen.pt',map_location='cpu',weights_only=True); seq=json.load(open(W/'accept_gen.json'))['variants']['bidir']
hits=a['rows']['bidir'][1].long().cumprod(1).sum(1)
hot=[set() for _ in range(40)]
for line in (D/'use.place').read_text().splitlines():
 l,e,b,r=map(int,line.split())
 if r: hot[l].add(e)
assert all(len(s)==275 for s in hot)
def ram(tag,c):
 p=pathlib.Path('budget47-'+tag+'.json');p.write_text(json.dumps(c)+'\n');out=subprocess.check_output(['../../gate/math_engine/iron-rule','ram','--model','ds41_iq1m_tp3','--config',p]);pathlib.Path(str(p)+'.log').write_bytes(out);o=json.loads(out);assert o['ok'];return o['step_us']/1000
for kind in ['code','prose']:
 docs=[]
 for i,d in enumerate(seq['per_seq'].values()):
  if d['kind']!=kind:continue
  rows=hits[a['who']==i].tolist();assert len(rows)==d['n'] and abs(1+sum(rows)/len(rows)-d['tau_all'])<1e-6;docs.append(rows)
 routes=json.load(open(D/f'test-{kind}/after.json'))['routes'];cold=sum(len(set(s)-hot[l]) for row in routes for l,s in enumerate(row));assert len(routes)==1200
 raw=dict(cards_experts_per_layer=275,rows=1,miss_rate=cold/288000,layer_overhead_us=549.2)
 overhead=549.2+(20-ram(kind+'base',raw))*25;raw['layer_overhead_us']=overhead;assert abs(ram(kind+'raw',raw)-20)<1e-6
 print(kind,cold,overhead)
 for dep in range(6):
  c=json.load(open(f'draft40-{kind}{dep+1}.json'));c['layer_overhead_us']=overhead
  cost=ram(kind+str(dep),c);acc=steps=0
  for rows in docs:
   i=0
   while i<len(rows):
    n=min(dep,rows[i]);i+=n+1;acc+=n;steps+=1
  tau=1+acc/steps
  if dep==5:assert round(tau,4)==seq[kind]['tau_walk']
  print(dep,steps,acc,*[round(x,4) for x in (tau,cost,20*tau-cost-.866,(cost+.866+49.89)/tau,(cost+.866+66.21)/tau)])
