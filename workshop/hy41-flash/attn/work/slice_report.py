#!/usr/bin/env python3
import re,sys,pathlib
s=pathlib.Path(sys.argv[1]).read_text()
a={}
for sp,pos,p,c,e,f in re.findall(r'MEASURED sparse=(\d+) pos=(\d+) plain=([0-9.]+) slice=([0-9.]+) us relL2=(\S+)/(\S+)',s):
    k=(int(sp),int(pos)); assert k not in a
    assert max(float(e),float(f))<=1e-6
    a[k]=(float(p),float(c))
assert set(a)=={(sp,pos) for sp in (0,1) for pos in (0,15,62,63,64,511,1200,4095)}
assert 'PASS slice64' in s and 'FAIL' not in s
for pos in (0,15,62,63,64,511,1200,4095):
    x,y=[sum(n*a[sp,pos][j] for sp,n in enumerate((30,12))) for j in (0,1)]
    print(f'DERIVED pos={pos} 42 layers {x:.1f}->{y:.1f} us, {x/y:.2f}x, delta {y-x:.1f}')
mean=sum(n*a[sp,pos][1] for sp,n in enumerate((30,12)) for pos in (0,15,62,63))/168
ratio=min(a[sp,63][0]/a[sp,63][1] for sp in (0,1))
print('short mean %.2f us; worst speedup at 63 %.2fx; %s' % (mean,ratio,'REFUTED' if mean>22.44 or ratio<2 else 'passes probe forecast only'))
