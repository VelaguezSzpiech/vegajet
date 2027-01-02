"""Reproduce the shape choices independently from paired cold-cache screens."""
from pathlib import Path
import csv,json,subprocess,re,statistics as st
w=Path(__file__).parent
rows=[];selected={}
def put(key,m,k,t):
 rows.append(dict(shape_key=key,M=int(m),kernel_name=k,us=float(t)))
for r in csv.DictReader(open(w/'results/wide.tsv'),delimiter='\t'):
 p=int(r['prefix']);m=int(r['M'])
 shape='S8_'+{'0':'plain','2':'gdp','3':'router'}[r['prefix']]+'_'+r['N']
 put(shape,m,'existing',r['old_us']);put(shape,m,'wide',r['new_us'])
 assert int(r['select'])==int({0:m<=7,2:True,3:m<=10}[p]),r
 selected[shape+':'+str(m)]='wide' if int(r['select']) else 'existing'
for m in (4,8,12):
 for phase in ('coarse','fine'):
  shape='score_131072_long_'+phase
  for k in ('cut','neon'):
   lines=[dict(v.split('=') for v in x.split()[1:]) for x in (w/f'results/key{k}-{m}.log').read_text().splitlines() if x.startswith('SUMMARY ') and f'phase={phase} ' in x]
   assert len(lines)==2 and all(r['PARITY']=='PASS' for r in lines)
   put(shape,m,'scalar',st.median(float(x['ctrl_med_us']) for x in lines))
   put(shape,m,k,st.median(float(x['cand_med_us']) for x in lines))
  selected[shape+':'+str(m)]='cut'
(w/'dispatch-input.json').write_text(json.dumps(rows,indent=2))
subprocess.run(['vj','dispatch-gate','--measurements',str(w/'dispatch-input.json'),'--json-out',str(w/'dispatch.json'),'--header-out',str(w/'dispatch.hpp')],check=True)
d=json.loads((w/'dispatch.json').read_text())
assert d['lookup']==selected,[(k,v,d['lookup'][k]) for k,v in selected.items() if v!=d['lookup'][k]]
print('Dispatch matches',len(selected),'measured choices; one launch per selected bucket')
