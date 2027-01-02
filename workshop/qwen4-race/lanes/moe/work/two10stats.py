from pathlib import Path
import json
for m in [30,16]:
 for order in [0,1]:
  data={}
  for f in [4,5]:
   p=Path(f'two{m}.{order}.{f}');s=p.with_suffix(p.suffix+'.json')
   if not p.exists() or not s.exists():continue
   meta=json.loads(s.read_text());text=p.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
   if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
   t={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith(('vj_q4_','two','raw9'))}
   data[f]=[t[f'{name}_up{f}']+t['moe8_quant' if i<=2 else 'raw9quant'] for i,name in enumerate(['stream','two0','two1','two2','two3'])]
   print('FORECAST',m,order,f,'up + quant (base, split, consecutive, raw split, raw consecutive)',data[f])
  if len(data)==2:
   us=[round(a*24+b*16,2) for a,b in zip(data[4],data[5])];print('up + quant us/step',us);print('best vs base us/step',round(min(us[1:])-us[0],2))
