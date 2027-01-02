from collections import Counter
from pathlib import Path
import json,sys
idx=Path('idx').read_bytes()
for m in [30,16]:
 def n(l):return sum((a+7)//8 for a in Counter(idx[l*512:l*512+8*m]).values())
 samples=[]
 for lo,hi in [(0,16),(16,24),(24,40)]:
  layers=sorted(range(lo,hi),key=n);half=len(layers)//2
  for part in [layers[:half],layers[half:]]:
   mean=sum(map(n,part))/len(part);l=min(part,key=lambda i:abs(n(i)-mean))
   samples.append((l,len(part)))
 old=new=0;ok=0
 for l,count in samples:
  if '--cases' in sys.argv:
   print(m,4 if l<24 else 5,192,l);continue
  p=Path(f'dist{m}.{l}');s=Path(str(p)+'.json')
  if not p.exists() or not s.exists():continue
  meta=json.loads(s.read_text());text=p.read_text();assert not meta['failed'] and not meta['warnings'] and 'BIT EXACT PASS' in text and 'TIME INVALID' not in text
  if meta['model']!='d6476e8ccf61':print('Version',meta['model'])
  t={x.split()[0].removeprefix('vj_q4_'):float(x.split()[3]) for x in text.splitlines() if x.startswith('vj_q4_')}
  a=sum(v for k,v in t.items() if not k.startswith('six')); b=sum(v for k,v in t.items() if k.startswith('six'))+t['moe8_quant']
  print('FORECAST',m,'layer',l,'T8',n(l),'count',count,'%.2f -> %.2f (%+.2f)'%(a,b,b-a));old+=a*count;new+=b*count;ok+=count
 if ok==40:print('FORECAST weighted us/step excl reduce',m,'%.1f -> %.1f (%+.1f)'%(old,new,new-old))
