#!/usr/bin/env python3
# Native A/B/A launch medians. A candidate is a probe win only when below
# both control medians. Whole-step credit is never inferred here.
import collections,math,re,sys
log=open(sys.argv[1]).read()
if 'FAIL' in log or log.count('BUNDLE PASS')!=1 or 'code_vram=1' not in log: raise SystemExit('missing complete VRAM-code pass')
for code,data in re.findall(r'code_vram=(\d)\n(.*?)BUNDLE PASS',log,re.S):
    groups=collections.defaultdict(list);heads=collections.defaultdict(list)
    for fmt,g,a,t in re.findall(r'(F32|BF16) groups=(\d+) arm=(\d) MEASURED ([\d.]+) us',data):
        groups[fmt,int(g)].append((int(a),float(t)))
    print('code_vram',code,'router, us, conservative savings')
    assert len(groups)==12
    for k,v in groups.items():
        assert [x for x,y in v]==[0,1,0]
        b,c,e=[y for x,y in v];print(k,b,c,e,round(min(b,e)-c,2))
    for t,h,k in re.findall(r'MEASURED ([\d.]+) us .*?heads=(\d+) .*? (vj_hy41_\w+) PASS',data):
        heads[k.removeprefix('vj_hy41_'),int(h)].append(float(t))
    print('head products, us. Two plain medians, then 8 and 16')
    for kind,base in [('k','absorb'),('v','values')]:
        for h in [10,11,21,22,32]:
            b,e=heads[base,h]; c,d=[heads['q8_'+kind+n,h][0] for n in ('8','16')]
            print(kind,h,b,e,c,d,round(min(b,e)-min(c,d),2))
        for name in (base,'q8_'+kind+'8','q8_'+kind+'16'):
            t=sum(n*min(heads[name,h]) for h,n in [(22,30),(11,12)])
            print(name,'weighted',round(t,1),'us/step')
