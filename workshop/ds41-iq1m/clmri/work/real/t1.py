import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clmri/work/real')
from sim import *
print('S315 experts',len(S315),'bytes',hbytes(S315), {d:len(v) for d,v in TEST.items()})
for m in (1,6):
    for d,t in TEST.items():
        print(f'm={m} {d:11s}',fmt(run(t,S315,36,m)))
