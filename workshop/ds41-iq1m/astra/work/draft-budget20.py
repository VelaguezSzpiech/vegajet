import json,subprocess,re
from pathlib import Path
for mode in ('q2','fp4'):
 lines=Path('dry20'+mode+'.log').read_text();weights=list(map(int,re.findall('draft=(\\d+) external',lines)))
 assert len(weights)==3
 scratch=5373952+3*5120*4
 for name in ('full','denseonly') if mode=='fp4' else ['full']:
  a=weights.copy()
  if name=='denseonly':a=[v-(768+768+tail)*3*5120//64*34*128 for v,tail in zip(a,(640,896,768))]
  for n in (263,272,273,275):
   config={'cards_experts_per_layer':n,'extra_bytes':[x+scratch for x in a]};path=f'{name}{mode}{n}.json'
   Path(path).write_text(json.dumps(config))
   r=subprocess.run(['../../gate/math_engine/iron-rule','ram','--model','ds41_iq1m_tp3','--config',path],text=True,capture_output=True)
   o=json.loads(r.stdout);Path(path+'.log').write_text(r.stdout)
   assert r.returncode in (0,2)
   print('DERIVED',mode,name,n,r.returncode,config['extra_bytes'],o['status'],o['reject_reasons'])
