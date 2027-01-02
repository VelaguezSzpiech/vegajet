from pathlib import Path
import json,re,subprocess,statistics as st,os
root=Path(__file__).parent
rows=[]; expect={}
def paired(key,m,n,ctrl,cand,t0,t1,ok):
 shape=f'{key}_{n}'
 for k,t in [(ctrl,t0),(cand,t1)]:rows.append(dict(shape_key=shape,M=int(m),N=int(n),regime=key,kernel_name=k,us=float(t)))
 expect[f'{shape}:{m}']=cand if ok else ctrl
def fields(s):return dict(x.split('=',1) for x in s.split() if '=' in x)
def log(key):return (root/'results'/f'{key}.log').read_text().splitlines()
for line in log('tile4'):
 p=line.split()
 if not p: continue
 if p[0]=='PREFIX':kind={'0':'mlp','2':'gdp','3':'router'}[p[1]]
 if 'CPU/control/new+guards exact 41 pairs median us' not in line:continue
 r=fields(line);delta=float(r['paired_delta'])
 paired(kind,r['M'],r['N'],'packed','strip8',p[10],p[12],delta>0 and float(r['delta_p10/p90'].split('/')[0])>0)
for line in log('cep4'):
 if 'bytewise guards PASS' not in line: continue
 r=fields(line);v=line.split('41 pairs us ')[1].split()
 paired('activation',r['M'],r['N'],'collapse_ep_separate','fused',v[0],v[2],float(v[4])>0)
for line in log('score4'):
 if 'SUMMARY ' not in line:continue
 r=fields(line)
 assert r['PARITY']=='PASS' and r['pairs']=='31'
 if r['3254_packed']=='YES':
  # Both already call the identical golden packed kernel. Do not book a gain.
  rows.append(dict(shape_key='score_standard_32768',M=int(r['M']),N=32768,regime='score_standard',kernel_name='packed_score',us=float(r['cand_med_us'])))
  expect['score_standard_32768:'+r['M']]='packed_score'
 else:
  paired('score_long_'+r['shape'],r['M'],r['nmax'],'block_score','grouped',r['ctrl_med_us'],r['cand_med_us'],float(r['diff_p10_us'])>0)
for m in (10,20,30):
 data=[fields(s)for s in log('tail4')if s.startswith('PAIRED M=%d '%m) and 'PASS' in s]
 assert len(data)==3
 # Distinct quality budgets: a speed comparison must never flip an expert
 # policy mid-request. This key is for admission guidance only.
 paired('opt_in_router',m,512,'full','tail10',*(st.median(float(x[f]) for x in data) for f in ('base','test')),all(float(x['delta'])>0 for x in data))
assert len(expect)==28
for line in log('other4'):
 if line.startswith('M') and 'isolated medians_us' in line:
  r=fields(line);paired('conv',line.split()[0][1:],8,'stock','parallel',r['A'],r['B'],float(r['paired_delta'])>0)
 if line.startswith('M') and 'local-sim' in line:
  r=fields(line);paired('latent',line.split()[0][1:],768,'stock','vector',r['stock'],r['latent'],float(r['paired_diff'])>0)
 if line.startswith('EXACT S+Y'):
  r=fields(line);m=r['M']
  if 'DROP' in line:
   # Paired interval includes zero. A faster median alone is insufficient.
   rows.append(dict(shape_key='recurrence_8',M=int(m),N=8,regime='recurrence',kernel_name='stock',us=float(r['base'])))
   expect['recurrence_8:'+m]='stock'
  else:paired('recurrence',m,8,'stock','recur64',r['base'],r['test'],float(r['delta'])>0)
assert len(expect)==37
inp=root/'dispatch-input.json';inp.write_text(json.dumps(rows,indent=2))
subprocess.run(['vj','dispatch-gate','--measurements',str(inp),'--json-out',str(root/'dispatch.json'),'--header-out',str(root/'dispatch.hpp')],check=True)
d=json.loads((root/'dispatch.json').read_text()); assert d['lookup']==expect,(d['lookup'],expect)
print('PASS',len(expect),'per-regime/M/N choices')
p=Path(os.environ['P'])/'tools/m5n/m5n_swarm_table.hpp'
with p.open('w') as f:
 print('// SPDX-License-Identifier: AGPL-3.0-only\n// Generated from paired Card 0 measurements by the swarm dispatch gate.\n#pragma once\nnamespace vegajet::m5n::swarm {',file=f)
 for fn,regime,cand in [('conv_parallel','conv','parallel'),('latent_row','latent','vector'),('recur64','recurrence','recur64'),('gdp_strip','gdp','strip8'),('router_strip','router','strip8'),('fuse_activation','activation','fused'),('long_score','score_long_','grouped')]:
  terms=[]
  for key,v in sorted(d['lookup'].items()):
   if v!=cand or not key.startswith(regime):continue
   shape,m=key.split(':')
   n=shape.split('_')[-1] if cand!='grouped' else shape.split('_')[-2].split('x')[0]
   terms.append(f'(m=={m} && n=={n})')
  assert terms
  print(f'constexpr bool {fn}(unsigned m,unsigned n) {{\n    return ' + ' ||\n           '.join(terms)+';\n}', file=f)
 print('} // namespace vegajet::m5n::swarm',file=f)
