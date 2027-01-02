import sys,re,numpy as np
src=open('/srv/dev/projects/hy41-flash/core/src/tools/hy41_accuracy_report.py').read().split("def rel(")[0]
sys.argv=['x','/srv/dev-bulk/builds/hy41/core/dump-acc']; exec(src)
S={}; s=None
for l in open('work/check/accuracy-acc6-summary.txt'):
    m=re.match(r'(\w+) positions',l)
    if m: s=m[1]
    m=re.match(r'\s+(nudge|e0|e1)\s+relL2.*logit diff med \S+ max (\S+)',l)
    if m: S[s,m[1]]=float(m[2])
for s in('o200','v200','o1m','v1m'):
    P=read(f'{D}/plain/{s}.hyg')[0]; N=read(f'{D}/plain/{s}n.hyg')[0]; b=max(abs(N[p]-P[p]).max() for p in P)
    for e in('e0','e1'):
        x=S[s,e]; lo,hi=(x-5e-5)/b,(x+5e-5)/b
        print(f'{s} {e}: arm printed {x:.4f}, nudge exact {b:.4e} -> ratio between {lo:.2f} and {hi:.2f}:', 'PASS' if hi<=3 else 'FAIL' if lo>3 else 'OPEN')
