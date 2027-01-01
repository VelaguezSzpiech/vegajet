#!/usr/bin/env python3
import pathlib, re, sys
text=pathlib.Path(sys.argv[1]).read_text()
rows={}
for sp,pos,p,c,e,f in re.findall(r'MEASURED sparse=(\d+) pos=(\d+) plain=([0-9.]+) ordered=([0-9.]+) us relL2=(\S+)/(\S+) bitwise',text):
    k=(int(sp),int(pos))
    if k in rows or not (float(e)<=1e-6 and float(f)<=1e-6): raise SystemExit('duplicate or invalid result')
    rows[k]=(float(p),float(c))
positions=(0,15,62,63,64,511,1200,4095)
if set(rows)!={(sp,pos) for sp in (0,1) for pos in positions} or 'PASS ordered bitwise' not in text or 'FAIL' in text: raise SystemExit('incomplete')
pairs={}
for sp,pos,s,p,e,f in re.findall(r'MEASURED sparse=(\d+) pos=(\d+) split=([0-9.]+) pipe=([0-9.]+) us relL2=(\S+)/(\S+) bitwise',text):
    k=(int(sp),int(pos))
    if k in pairs or not (float(e)<=1e-6 and float(f)<=1e-6): raise SystemExit('duplicate or invalid pair')
    pairs[k]=(float(s),float(p))
if pairs.keys()!=rows.keys(): raise SystemExit('incomplete bundle')
for k in rows: rows[k]+=pairs[k]
for pos in positions:
    x,y,s,p=[sum(n*rows[sp,pos][j] for sp,n in enumerate((30,12))) for j in range(4)]
    if min(x,y,s,p)<=0: raise SystemExit('invalid timing')
    print(f'DERIVED pos={pos} 42 layers plain={x:.1f} direct={y:.1f} split={s:.1f} pipe={p:.1f} us')
    if pos==1200:
        print('long proxy, not whole step: split', 'REFUTED' if s>42*76.205 else 'within budget',
              'pipe', 'REFUTED' if p>42*50 or p>=s else 'within budget')
mean=sum(n*rows[sp,pos][1] for sp,n in enumerate((30,12)) for pos in positions[:4])/168
print('short mean %.2f us; %s' % (mean,'REFUTED' if mean>22.51 else 'passes probe forecast only'))
