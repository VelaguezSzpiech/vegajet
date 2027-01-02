import json,sys
import numpy as np
E=[1,2,4,6,8,10,13,17]; P=[.3,.3,.35,.5,.6,.75,.85,.9,.95]
D=[]
for l in open('real.log'):
    if l.startswith('VJ_M5N_GATE'):
        d=json.loads(l.split(' ',1)[1])
        if 'fast' in d['id']: D+= [(d['id'],*x) for x in d['drafts']]
print(len(D),'drafts, depths',sorted({x[1] for x in D}))
for dep in (1,2,3):
    for E2,name in ((E,'now'),([.25,.5,1,1.5,2,3,4,6],'finer')):
        r=[]
        for b in range(9):
            lo=E2[b-1] if b else -1; hi=E2[b] if b<8 else 1e9
            h=[x[3] for x in D if x[1]==dep and lo<=x[2]<hi]
            r.append('%s:%d/%d=%.2f'%(('%g+'%max(lo,0)),sum(h),len(h),sum(h)/max(1,len(h))))
        print(dep,name,' '.join(r))
