# fit5.py   per launch: us = C + units * (a * counted arithmetic + b * bytes at 842 GB/s) for launches in the saturated range; how much do the two overlap?
from trace5 import R; import json,numpy as np,collections
O=json.load(open('ops.json')); BY=dict(iq4xs=136,iq3s=110,iq3xxs=104,iq2s=82,iq2xxs=66)
for d,B in (('up',6),('down',2)):
    A=[];y=[];tag=[]
    for r in R:
        p,l,dd,f,t,nt,g,us,_=r
        if dd!=d: continue
        o=O[f'{d}_{f}_{t}'] if f'{d}_{f}_{t}' in O else O[f'up_{f}_{t}']; a=B*(o['valu']+o['mac']+o.get('lds',0)+o['salu']*0)*4/1725.; m=256*B*BY[f]*60/842e3; u=g/60
        A.append((1,u*a,u*m)); y.append(us); tag.append((f,t,a,m,u))
    A=np.array(A);y=np.array(y); 
    x,res,_,_=np.linalg.lstsq(A,y,rcond=None); e=A@x-y; print(d,'C %.1f arithmetic x %.2f bytes x %.2f'%tuple(x),'rms %.1f us of %.0f'%(np.sqrt(np.mean(e**2)),y.mean()))
    by=collections.defaultdict(list)
    for q,ee,yy in zip(tag,e,y): by[q[:4]].append((ee,yy,q[4]))
    for k,v in sorted(by.items()): 
        v=np.array(v); s=np.polyfit(v[:,2],v[:,1],1); print('  %-7s T%d counted arithmetic %.1f bytes %.1f | measured per 60 groups: slope %.1f, mean %.1f | model error %.0f'%(*k[:2],k[2],k[3],s[0],(v[:,1]/v[:,2]).mean(),v[:,0].mean()))
