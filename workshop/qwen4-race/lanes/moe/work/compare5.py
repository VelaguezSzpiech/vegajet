import csv, json
from pathlib import Path
from collections import defaultdict
version='d6476e8ccf61'
trace=defaultdict(list)
for r in csv.DictReader(open('/srv/dev/projects/qwen4-race/swarm/mri/trace_launches.csv')):
 if r['context']=='118K' and r['drafts']=='0' and r['card']=='1' and r['chats'] in ['16','30'] and (r['part'].startswith('experts') or r['kernel']=='vj_q4_moe_plan'):
  trace[int(r['chats']),r['kernel'][6:]].append(float(r['us']))

def times(p):
 if not p.exists() or not p.stat().st_size:return {}
 lines=p.read_text(); assert 'TIME INVALID' not in lines and 'BIT EXACT PASS' in lines,p
 s=Path(str(p)+'.json')
 if s.exists():
  j=json.loads(s.read_text());assert j['model']==version and not j['failed'] and not j['warnings'],(s,j['model'],j['warnings'])
 return {l.split()[0].removeprefix('vj_q4_'):float(l.split()[3]) for l in lines.splitlines() if l.startswith(('vj_q4_','all_','plan_all'))}

def arm(typ,fmt):
 d=fmt+1
 if typ=='cap4':return [f'prefill_up_q{fmt}k',f'moe_dn_grp_f32_q{d}k_q8','moe_plan','moe_reduce']
 if typ=='cap8':return [f'moe8_up{fmt}',f'moe8_dn{d}','plan8','moe_reduce']
 if typ=='tile':return [f'epi_lds{fmt}',f'pack8_256_dn{d}','plan8','moe_reduce','moe8_quant']
 if typ=='stride':return [f'stride_up{fmt}',('stride_dn5' if d==5 else 'pack8_256_dn6'),'plan8','moe_reduce','moe8_quant']
 if typ=='once':return [f'all_up{fmt}',f'all_dn{d}','plan_all','moe_reduce','moe8_quant']
print('Simulator',version,'; MEASURED 118K card 1 vs FORECAST proxy, us/step')
for m in [30,16]:
 for pat,arms in [('newtile',['cap4','cap8','tile']),('final3.',['tile','stride']),('final2.',['tile','stride']),('newonce',['tile','once'])]:
  data=[times(Path(f'{pat}{m}.{f}')) for f in [4,5]]
  if not all(data):continue
  if pat=='newtile':
   t={**data[0],**data[1]}
   for (rows,name),v in sorted(trace.items()):
    if rows!=m:continue
    sim=t[name]*len(v); measured=sum(v); pct=100*(sim/measured-1)
    print(m,name,'MEASURED %.2f FORECAST %.2f gap %+.2f (%+.1f%%)'%(measured,sim,sim-measured,pct), 'OK' if abs(pct)<=15 else 'MISS')
  for i,name in enumerate(arms):
   total=0
   for f,t in zip([4,5],data):
    up,dn,*other=arm(name,f)
    total+=t[up]*(24 if f==4 else 16)+t[dn]*(16 if f==4 else 24)+20*sum(t[k] for k in other)
   if i==0: prev=total
   print(m,pat,name,'FORECAST %.1f delta %+.1f'%(total,total-prev));prev=total
