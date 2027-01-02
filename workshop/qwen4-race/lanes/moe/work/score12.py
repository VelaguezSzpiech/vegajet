from pathlib import Path
import sys,collections
for prefix in sys.argv[1:]:
 for m in (30,16):
  tot=collections.Counter();nc=collections.Counter()
  for p in sorted(Path('.').glob(f'{prefix}.{m}.*.log')):
   s=p.read_text();assert 'TIME INVALID' not in s,p
   if 'BIT EXACT PASS' not in s:continue
   for row in s.splitlines():
    z=row.split()
    if len(z)<4 or z[0]=='vj_q4_moe8_quant' or z[0].split('_')[-1] not in ('up4','up5','dn5','dn6'):continue
    tag='base' if z[0].startswith('vj_q4_') else z[0].split('_')[0];kind=z[0].split('_')[-1];tot[tag,kind]+=float(z[3]);nc[tag,kind]+=1
  if not nc:continue
  fmt={'up4':24,'up5':16,'dn5':16,'dn6':24};keys=[k for k in fmt if nc['base',k]];print('FORECAST',prefix,m,keys,'cases',[nc['base',k] for k in keys]);
  for t in sorted(set(t for t,k in nc)):
   if any(nc[t,k]!=nc['base',k] for k in keys):continue
   a=[tot[t,k]/nc[t,k] for k in keys]; delta=[(v-tot['base',k]/nc['base',k])*fmt[k] for v,k in zip(a,keys)];print(t,*map(lambda x:round(x,2),a),'us/step',round(sum(v*fmt[k] for v,k in zip(a,keys)),1),'delta',round(sum(delta),1))
