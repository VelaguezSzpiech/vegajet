from pol import *
R_=lambda V,B,C:run(PROSE,V,B,C)[0]
for n,B,C in (('today',B8,C8),('commit hidden',B8,0),('v8 forecast 2.2/.35',2.2,.35),('draft+commit halved',B8/2,C8/2),('both at no time (not possible for a fresh draft)',0,0)):
    lo,hi=.2,1.2
    for _ in range(9):
        m=(lo+hi)/2; lo,hi=(m,hi) if R_([v*m for v in V8],B,C)>170 else (lo,m)
    print('%-50s rule today %.1f | 170 needs steps x %.2f = one row %.1f, two %.1f, six %.1f ms'%(n,R_(V8,B,C),lo,V8[1]*lo,V8[2]*lo,V8[6]*lo),flush=True)
