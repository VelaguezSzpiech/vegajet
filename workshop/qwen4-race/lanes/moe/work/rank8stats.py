from pathlib import Path
import json
for m in [30,16]:
 data={}
 for f in [4,5]:
  p=Path(f'rank{m}.{f}');s=p.with_suffix(p.suffix+'.json')
  if not p.exists() or not s.exists():continue
  meta=json.loads(s.read_text());text=p.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
  if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
  data[f]={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith(('vj_q4_','heavy','light'))}
 if len(data)!=2:continue
 for i,prefix in enumerate(('stream','heavy','light')):
  up=sum((24 if f==4 else 16)*data[f][f'{prefix}_up{f}'] for f in [4,5])
  dn=16*data[4][f'{prefix}_dn5' if i else 'stride_dn5']+24*data[5][f'{prefix}_dn6' if i else 'stream_dn6']
  overhead=20*sum(t[prefix+'_plan' if i else 'plan8']+t['moe8_quant'] for t in data.values())
  total=up+dn+overhead
  if not i:base=total
  print('FORECAST',m,prefix,'up %.1f down %.1f overhead %.1f total excl reduce %.1f delta %+.1f'%(up,dn,overhead,total,total-base))
