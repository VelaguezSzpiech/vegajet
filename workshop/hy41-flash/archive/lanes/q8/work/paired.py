#!/usr/bin/env python3
# Require both passes. Pick by worse median, not best observation. Recompute
# bandwidth from payload against 862 GB/s; older logs use 840 GB/s.
import re,sys,collections,math
raw=open(sys.argv[1]).read()
if 'WRONG' in raw or 'RAS unchanged' not in raw or raw.count('hy41_q8s_probe: PASS')!=2:
    raise SystemExit('not two clean passes')
rows=collections.defaultdict(list)
for shape,arm,groups,us,rate,rel in re.findall(r'MEASURED args=card (\S+)\s+(\S+)\s+(\d+) groups chain\s+([\d.]+) us .*? (\d+) GB/s,.*?relL2 (\S+)',raw):
    if not 0<float(rel)<=1e-6: raise SystemExit('invalid accuracy')
    rows[shape,arm,int(groups)].append((float(us),int(rate),float(rel)))
assert rows and all(len(r)==2 for r in rows.values())
for shape in dict.fromkeys(k[0] for k in rows):
    print(f'{shape:11}',end='')
    for cls in ('b','q','x'):
        opts=[(max(v[0] for v in rows[k]),k) for k in rows if k[0]==shape and (k[1][0] if k[1][0] in 'bx' else 'q')==cls]
        if not opts: print(' '*41,end='');continue
        _,k=min(opts); a,b=rows[k]
        print(f'{k[1]:6}/{k[2]:3} {a[0]:5.2f}/{b[0]:5.2f} {min(a[1],b[1])/8.62:3.0f}% {max(a[2],b[2]):.1e}   ',end='')
    print()
print('max relL2',max(x[2] for v in rows.values() for x in v))
