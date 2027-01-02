#!/usr/bin/env python3
# Require the best native arm to be beaten on BOTH sides of the comparison.
import collections,math,re,sys
log=open(sys.argv[1]).read()
if 'FAIL' in log or log.count('BUNDLE PASS')!=1 or 'code_vram=1' not in log or 'kernel code in card memory' not in log: raise SystemExit('missing complete VRAM-code pass')
for code,data in re.findall(r'code_vram=(\d)\n(.*?)(?:\nPASS\n)',log,re.S):
    groups=collections.defaultdict(dict)
    for t,lo,hi,pct,shape,arm,g,r in re.findall(r'MEASURED ([\d.]+) us \(([\d.]+)\.\.([\d.]+)\) ([\d.]+)% of 862 GB/s (\d+x\d+) vj_hy41_q8_(\S+) g=(\d+) relL2=(\S+) exact',data):
        assert 0<float(r)<=1e-6
        groups[shape].setdefault((arm,g),[]).append(float(t))
    assert len(groups)==18
    print('code_vram='+code+' shape  base_best_both  tile_best   role60   role240  decision')
    for sh,arms in groups.items():
        old=[v for (k,g),v in arms.items() if k.startswith('row1')];assert len(old)==4 and all(len(r)==2 for r in old)
        base=min(min(r) for r in old)
        cand=min([(v[0],k) for (k,g),v in arms.items() if k.startswith('short')],default=(math.inf,'-'))
        r60,r240=(arms['role_q',g][0] for g in ('60','240'))
        print(f'{sh:12s} {base:6.2f} {cand[1]:9s} {cand[0]:6.2f} {r60:7.2f} {r240:7.2f}',min((base*.99,'keep'),cand,(r60,'role60'),(r240,'role240'))[1])
