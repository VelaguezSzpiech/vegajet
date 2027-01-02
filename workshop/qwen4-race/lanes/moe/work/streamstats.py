from pathlib import Path
import json
for m in (30,16):
 stats=[]
 for fmt in [4,5]:
  path=Path(f'stream{m}.{fmt}');sp=Path(str(path)+'.json')
  if not sp.exists():continue
  meta=json.loads(sp.read_text());text=path.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
  if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
  t={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith('vj_q4_')}
  for arm,d6 in [('stride','pack8_256_dn6'),('stream','stream_dn6')]:
   up=t[f'{arm}_up{fmt}']*(24 if fmt==4 else 16)
   dn=16*t['stride_dn5'] if fmt==4 else 24*t[d6]
   stats.append((arm,up,dn,20*(t['plan8']+t['moe_reduce']+t['moe8_quant'])))
 if len(stats)!=4: continue
 for a in ('stride','stream'):
  parts=[sum(s[i] for s in stats if s[0]==a) for i in range(1,4)]
  if a=='stride': base=sum(parts)
  print('FORECAST',m,a,'up %.1f down %.1f overhead %.1f total %.1f delta %+.1f'%(*parts,sum(parts),sum(parts)-base))
