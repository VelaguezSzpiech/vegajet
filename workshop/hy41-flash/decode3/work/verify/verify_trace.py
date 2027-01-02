#!/usr/bin/env python3
"""verify_trace.py LOG...   MRI lines of passes over several rows: us a part and card, by rows, entry and case (sum over the layers, stamps included)."""
import re,sys,collections
for f in sys.argv[1:]:
    D=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0,0,0,0]))
    for l in open(f,errors='replace'):
        m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+) rows=(\d) entry=(\d+) case=(\w+)',l)
        if m:
            v=D[(m[6],m[7],m[8])][m[2]]; v[int(m[3])]+=float(m[4])
            if m[3]=='0': v[3]+=int(m[5]); v[4]+=1
    for k in sorted(D):
        print(f.split('/')[-1],'rows',k[0],'entry',k[1],k[2],'sum',[round(sum(v[c] for v in D[k].values())) for c in range(3)],'launches',sum(v[3] for v in D[k].values()))
        for p,v in sorted(D[k].items(),key=lambda x:-max(x[1][:3])): print('  %-26s x%3d  %7.1f %7.1f %7.1f'%(p,v[3],*v[:3]))
