from pathlib import Path
import json
for m in [30,16]:
 data={}
 for f in [4,5]:
  p=Path(f'ol{m}.{f}');s=p.with_suffix(p.suffix+'.json')
  if not p.exists() or not s.exists():continue
  meta=json.loads(s.read_text()); text=p.read_text(); assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
  if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
  t={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith(('vj_q4_','stripe','ol'))}
  up=[t[f'stride_up{f}']]+[t[f'ol{v}_up{f}'] for v in range(4)]
  print('FORECAST',m,f,'up (base,0,1,2,3) us/layer',up)
  data[f]=up
  if f==5:
   down=[t['pack8_256_dn6'],t['stripe256'],t['stripe512']];print('Q6K down (base,256,512) us/layer',down)
 if len(data)==2:
  us=[round(a*24+b*16,2) for a,b in zip(data[4],data[5])];print('up us/step',us,'dn6 us/step',[round(24*a,2) for a in down]);print('best vs base us/step',round(min(us)-us[0]+24*(min(down)-down[0]),2))
