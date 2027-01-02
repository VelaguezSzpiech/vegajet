from pathlib import Path
import os,json,sys
sys.path.insert(0,str(Path(os.environ['P'])/'tools/m5n'))
from fast_report import *
root=Path(os.environ['B'])
x=parse(root/'baseline.log'); rev=parse(root/'controls.log')
assert len(x)==232
base={(r['stop'],r['c'],r['name']):r for r in x if r['op']=='decode' and not r['m']}
spec={(r['stop'],r['c'],r['name']):r for r in x if r['op']=='decode' and r['m']}
raw={(r['stop'],r['c'],r['name']):r for r in rev if r['op']=='reverse' and 'total' in r}
assert set(base)==set(spec) and len(base)==24
matches=0
seen=0
for key,r in base.items():
    a=spec[key]
    diff=compare(r,a)
    matches+=a['c']-len(diff)
    if not diff:continue
    if key not in raw:
        if '--partial' in sys.argv:continue
        raise RuntimeError(f'missing reverse arm {key}')
    b=raw[key]
    assert set(r['results'])==set(b['results'])
    assert all(t['ids']==b['results'][i]['ids'] for i,t in r['results'].items())
    assert set(a['splits'])==set(b['splits'])
    for d in diff:
        i=d['i']
        y=b['splits'][i]
        assert (d['at'],d['raw'],d['choice'])==(y['at'],y['choice'],y['raw'])
        label='near' if max(y['rank'],d['rank'])<=2 and min(y['gap'],d['gap'])>=0 and max(y['gap'],d['gap'])<=.25 else 'investigate'
        print(*key,i,d['at'],'width',y['m'],d['m'],'ranks',y['rank'],d['rank'],'gaps',round(y['gap'],5),round(d['gap'],5),label)
        seen+=1
print(matches,'identical lanes',seen,'logit pairs out of',sum(v['c'] for v in base.values()))
