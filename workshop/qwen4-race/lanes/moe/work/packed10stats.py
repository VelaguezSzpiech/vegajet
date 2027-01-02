from pathlib import Path
import json
for m in [30,16]:
 for order in [0,1]:
  data={}
  for f in [5,6]:
   p=Path(f'p10{m}.{order}.{f}');s=p.with_suffix(p.suffix+'.json')
   if not p.exists() or not s.exists():continue
   meta=json.loads(s.read_text());text=p.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
   if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
   t={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith(('vj_q4_','d0_','d1_','d2_','d3_'))}
   data[f]=[t[f'{name}_dn{f}'] for name in ['stride' if f==5 else 'stream','d0','d1','d2','d3']]
   print('FORECAST',m,order,f,'down (base, overlap, masked, direct, prefetch)',data[f])
  if len(data)==2:
   us=[round(a*16+b*24,2) for a,b in zip(data[5],data[6])];print('down us/step',us);print('best vs base us/step',round(min(us[1:])-us[0],2))
