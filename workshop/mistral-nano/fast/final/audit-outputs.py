"""Read-only cross-checks for the final evidence directory."""
from pathlib import Path
import json,re,hashlib,subprocess
w=Path(__file__).absolute().parent
b=w.parent
p=Path('/srv/dev/projects/m5n-fast')
def data(f):return json.loads((w/f).read_text())
def proof(f):return (w/'proof'/f).read_text()
def has(f,*strings):
 text=proof(f)
 for x in strings:assert x in text,(f,x)
legacy=data('legacy/runs/guardedt4/report.json')
assert legacy['verdict']=='PASS' and legacy['sizes']==[8,9,10] and set(legacy['checks'])==set('status batches lease slot_isolation failures'.split())
has('legacy-installed.log','10 replies 10 expected answers 10','PASS installed client q8')
has('pi-tool-golden.log','MEASURED 10 calls','PASS installed Pi extension q8')
has('acp.log','agy commands','agy1 commands','nano-swarm')
has('verify-installed-final.log','PASS 13/13','943','36 settings')
assert (b.parent/'SWARM.md').read_bytes()==(p/'tools/m5n/SWARM.md').read_bytes()
print('PASS golden, 8/9/10, installed 10, skills, discovery, docs')
for name in ['fast','fast-turbo','fast-turbo-max','swarm-turbo-max']:
 has(name+'-toggle.log','PASS HTTP alias', ' 0.85 ',' 0.625 ',' 0 ')
 if name.startswith('fast'):
  has(name+'-delegate.log','PASS 5 refused','1 replies 1 expected answers 1','2 replies 2 expected answers 2','4 replies 4 expected answers 4','PASS installed client '+name)
 else:
  has(name+'-heretic.log','10 / 10','Refused mismatched request')
 if name!='fast':
  has(name+'-tool.log','PASS installed Pi extension '+name)
  for suffix in ('','-concise'):
   assert re.findall(r'\d+',proof(name+'-'+name+suffix+'.txt'))==['19']
has('fast-turbo-tool.log',*(f'MEASURED {n} calls'for n in [1,2,4]))
for n in (1,2):has('fast-turbo-tool-agy'+str(n)+'.log','PASS installed Pi extension fast-turbo','MEASURED 2 calls')
has('swarm-turbo-max-tool.log','MEASURED 8 calls','MEASURED 10 calls')
assert proof('shells.log').count('PASS local shell')==8
print('PASS aliases, scales, real delegate, Pi extension, terminal routes, Heretic opt-in')
for name,cohort,sizes in [('fast','installed',[1,2,4]),('fast-turbo','concise',[2]),('fast-turbo-max','concise',[4])]:
 q=data(f'proof/{name}-{cohort}-report.json')
 h=data(f'proof/{name}-health.json')
 assert q['finished'] and q['all_facts']==3*sum(sizes)
 assert h['thermal_ok']and h['timed_no_observed_pause']and h['ue']==h['de']==0
 assert sorted((a['c'],a['turn'])for a in q['pi'])==[(c,i)for c in sizes for i in [1,2]]
 ids=[i for a in q['pi']for i in a['ids']]
 assert sorted(ids)==sorted(t['id'] for t in h['turn_bounds'])
 assert q['all_facts']==sum(x['hits'] for x in q['facts'])
 if name=='fast':
  assert q['growth']['hits']==3 and q['growth']['prompt']==524160 and h['growth_attributed']
  assert abs(q['growth']['estimated_extra_s']-h['lease_pause_ms']/1000)<.25
 print('PASS',name,'facts',q['all_facts'],'Pi turns',len(ids),'visible',sum(x['visible'] for x in q['pi']),'of',256*len(ids))
for name in ('golden-q8','fast','fast-turbo','fast-turbo-max','swarm-turbo-max'):
 h=data('proof/'+name+'-health.json')
 assert h['release'][1]==3 and h['release'][3]==0 and h['ue']==h['de']==0 and h.get('thermal_ok',name=='golden-q8')
 if name=='golden-q8':
  log=(w/'logs/golden-q8.log').read_text()
  mem,junc,vr=re.findall(r'peak mem=(\[.*?\])C junction=(\[.*?\])C card48_vrmem1=(\d+)',log)[-1]
  assert max(json.loads(mem))<=71 and max(json.loads(junc))<=88 and int(vr)<126 and not h['pauses']
 assert h['grant']['cards']==[0,1,2] and h['grant']['power_cap']==175 and h['grant']['mclk_mhz']==1140
 assert h['vr']<126 and all(g<=30.2 and j<=88 and m<=71 for g,j,m in h['cards'])
assert data('proof/stop-recovery-check.json')['verdict']=='clearable'and data('proof/stop-after.json')['mode']=='managed'
assert not any(data('../swarm4/promotion.json')[p]['eligible'] for p in ('q8','turbo','max'))
assert data('../spec5/decision.json')['decision']=='DROP'
assert subprocess.check_output(['git','-C',str(p),'rev-parse','nano-swarm-golden^{}']).decode().strip().startswith('3254e2a4')
assert len((b/'PROTECTED.sha256').read_text().splitlines())==1737
for label in ['deploy-review','deploy-delta','installed-review']:
 assert (b/'agents'/label/'RESULT.md').read_text().strip().endswith('VERDICT: PASS')
print('PASS hardware, all releases, golden tag, withheld promotions, earlier external reviews')
