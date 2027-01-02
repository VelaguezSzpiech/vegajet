"""census.py TRACE ROWS ARM DAG : own time per kernel and role, mean of cards 1 and 2 and card 0."""
import sys,collections,statistics as st
f,rows,arm,dag=sys.argv[1:5]; src=open(dag).read(); sys.argv=['d',f,rows,arm]; exec(src)
C=collections.defaultdict(lambda:[0,0.])
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    for k in N:
        c=C[role.get(k,'?') if k.part!='routed' else 'routed',k.n,0 if k.r==0 else 1]; c[0]+=1/len(res)/(1 if k.r==0 else 2); c[1]+=pure[k]/len(res)/(1 if k.r==0 else 2)
for key in sorted({a[:2] for a in C},key=lambda a:-max(C.get(a+(0,),[0,0])[1],C.get(a+(1,),[0,0])[1]))[:44]:
    a,b=C.get(key+(0,),[0,0.]),C.get(key+(1,),[0,0.]); print(f'{key[0]:14s}{key[1]:30s} card 0 {a[0]:5.0f} x {a[1]/max(a[0],1e-9):6.1f} = {a[1]:6.0f} | cards 1,2 {b[0]:5.0f} x {b[1]/max(b[0],1e-9):6.1f} = {b[1]:6.0f}')
