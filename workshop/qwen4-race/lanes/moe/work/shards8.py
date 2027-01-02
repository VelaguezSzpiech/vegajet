from pathlib import Path
import json
for m in [30,16]:
 data={}
 for f in [4,5]:
  for w in [160,192]:
   p=Path(f'shard{m}.{f}.{w}');s=p.with_suffix(p.suffix+'.json')
   if not p.exists() or not s.exists():continue
   meta=json.loads(s.read_text());text=p.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
   t={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith('vj_q4_')}
   data[f,w]=(t[f'stride_up{f}'],t['stride_dn5' if f==4 else 'pack8_256_dn6'])
  if (f,160) in data and (f,192) in data:
   a,b=data[f,160],data[f,192];print('FORECAST',m,f,'up ratio %.4f time per column ratio %.4f dn ratio %.4f'%(b[0]/a[0],b[0]/a[0]*5/6,b[1]/a[1]))
 if len(data)==4:
  for w in [160,192]:
   u=24*data[4,w][0]+16*data[5,w][0];d=16*data[4,w][1]+24*data[5,w][1];print(m,w,'FORECAST up %.1f down %.1f total %.1f'%(u,d,u+d))
