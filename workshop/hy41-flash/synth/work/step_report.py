#!/usr/bin/env python3
"""One-load synthetic comparisons. Never give speed credit to an incomplete or unequal run."""
import collections, re, sys
runs = {}
for line in open(sys.argv[1]):
    if line.startswith('== RANGE '):
        start, steps = map(int,re.findall(r'\d+',line)[:2]); runs[start] = arms = {}
    elif line.startswith('MEASURED arm='):
        name,t = re.match(r'MEASURED arm=(\S+).*?: (\d+) us',line).groups()
        assert name not in arms
        arms[name] = dict(t=int(t),same=not arms,levels=collections.defaultdict(float))
    elif line.startswith('EQUAL arm='):
        name,bad,n,worst,other = re.match(r'EQUAL arm=(\S+): (\d+) of (\d+) steps over relL2 \S+, worst (\S+), (\d+) other',line).groups()
        arms[name]['same'] = int(n)==steps and int(bad)==int(other)==0 and float(worst)==0
    elif line.startswith('LEVEL arm='):
        x = dict(w.split('=') for w in line.split()[1:]); a = arms[x['arm']]
        a['levels'][x['card'],x['part']] += float(x['us'])
if set(runs)!={0,1000}: sys.exit('Incomplete ranges')
for start,arms in runs.items():
    assert arms.keys()==runs[0].keys() and len(arms)>1
    base = next(iter(arms.values()))['t']
    for name,a in arms.items():
        def total(*parts): return round(max(sum(a['levels'].get((str(r),p),0) for p in parts) for r in range(3)))
        assert all((str(r),'head') in a['levels'] for r in range(3))
        print(start,name,a['t'],'us',round(1e6/a['t'],1),'tok/s',round(1e6/a['t']/261*100,1),'% ceiling',base-a['t'],'us saved','exact' if a['same'] else 'NOT EXACT','head',total('head'),'send+producer',total('site_attn','site_ffn','out','ffn_out','close','site_head'))
