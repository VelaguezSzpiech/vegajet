import json
from pathlib import Path
for m in [30,16]:
 data={}
 for f in [4,5]:
  p=Path(f'front{m}.{f}');s=p.with_suffix(p.suffix+'.json')
  if not p.exists() or not s.exists():continue
  meta=json.loads(s.read_text());text=p.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
  if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
  data[f]={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith('vj_q4_')}
 if len(data)!=2:continue
 for i,plan in enumerate(('plan8','front_plan')):
  prefix='front' if i else 'stream'
  up=sum((24 if f==4 else 16)*data[f][f'{prefix}_up{f}'] for f in [4,5])
  # Same down symbols in both arms. Don't credit any savings from cache order.
  dn=16*data[4]['stride_dn5']+24*data[5]['stream_dn6']
  overhead=20*sum(t[plan]+(0 if i else t['moe8_quant']) for t in data.values())
  total=up+dn+overhead
  if not i:base=total
  print('FORECAST',m,plan,'up %.1f down %.1f overhead %.1f total excl reduce %.1f delta %+.1f'%(up,dn,overhead,total,total-base))
