import json,pathlib,subprocess,re
D=pathlib.Path('../../main/work/t26/split26');G='../../gate/math_engine/iron-rule';M='ds41_iq1m_tp3'
def run(kind,p,name):
 f=pathlib.Path('draft40-'+name+'.json');f.write_text(json.dumps(p,indent=2)+'\n')
 r=subprocess.run([G,kind,'--model',M,'--config' if kind=='ram' else '--proposal',f],stdout=subprocess.PIPE)
 assert r.returncode in (0,2);o=json.loads(r.stdout);pathlib.Path(str(f)+'.log').write_bytes(r.stdout);return o
fit=[0]*15360
for kind in ['code','prose']:
 for line in (D/f'fit-{kind}/counts').read_text().splitlines():
  l,e,c=map(int,line.split());fit[l*384+e]+=c
hot=[set() for _ in range(40)]
for line in (D/'use.place').read_text().splitlines():
 l,e,b,r=map(int,line.split());
 if r: hot[l].add(e)
for l,s in enumerate(hot):s.remove(min(s,key=lambda i:(fit[l*384+i],-i)))
assert all(len(s)==274 for s in hot)
weights=list(map(int,re.findall('draft=(\\d+) external',pathlib.Path('dry20fp4.log').read_text())))
extra=[]
for r,w in enumerate(weights):
 pitch=lambda n:3*5120*n//64*34
 extra.append(w+5373952+3*5120*4-128*pitch(1536+[640,896,768][r])+18*pitch([768,896,768][r]))
print('extra',extra)
old=json.load(open('/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2/data/accept_gen.json'))['variants']['bidir']
for kind in ['code','prose']:
 rows=json.load(open(D/f'test-{kind}/after.json'))['routes']; assert len(rows)==1200
 for m in [1,2,3,4,5,6]:
  cold=unique=0
  for j in range(0,len(rows),m):
   for l in range(40):
    s=set.union(*(set(t[l]) for t in rows[j:j+m]));unique+=len(s);cold+=len(s-hot[l])
  cfg=dict(cards_experts_per_layer=274,extra_bytes=extra,rows=m,miss_rate=cold/unique)
  o=run('ram',cfg,kind+str(m));assert o['ok']
  if m==1:base=cfg; print(o['memory']);continue
  floor=o['step_us']/1000; link=sum(18*pitch(n) for n in (768,768,896))/7160000
  print(kind,m,cold,unique,round(floor,3),round(o['copied_bytes_per_step']/1e6,2),round(link,3),round((floor+link+.866)/29.6,3),old[kind]['tau_walk'])
  if m==6:
   proof=dict(id='draft40-'+kind,before=base,after=cfg,evidence={k:dict(label='DERIVED',source='t26 held out union and B6 staged image, see DRAFT.md') for k in cfg},refuted_if='Fewer than 6 committed, overdraft or no throughput gain over raw')
   v=run('ram-prove',proof,kind+'-proposal');assert not v['ok'];print(v['verdict'],v['reasons'])
