# per pass: 1-row and 3-row target without RAM wait, slowest quarter, and whether p8 was written just before
import re,sys
from statistics import median as md
for L in sys.argv[1:]:
    print(L.split('/')[-1]); P=[]; form=None; fresh=False; key=None; last=-1
    for l in open(L,errors='replace'):
        m=re.search(r'DENSEFORM (\w+)',l)
        if m: form=m[1]; fresh=True; continue
        m=re.match(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) .*?target=([\d.]+)ms.*? ram_wait=(\d+)us',l)
        if m:
            s=int(m[3])
            if (m[1],m[2])!=key or s<=last: P.append((m[1],m[2],form,fresh,[])); fresh=False; key=(m[1],m[2])
            last=s; P[-1][4].append((int(m[4]),float(m[5])-int(m[6])/1e3))
    for a,p,f,fr,S in P:
        if len(S)<50: continue
        g=lambda r:[t for q,t in S if q==r]; o=g(1)
        print(f'  {a:32} {p:14} {f} {"just written" if fr else "-":12} 1 row {md(o):6.2f} (max quarter {max(md(o[i*len(o)//4:(i+1)*len(o)//4] or [0]) for i in range(4)):6.2f})  3 rows {md(g(3) or [0]):6.2f}')
