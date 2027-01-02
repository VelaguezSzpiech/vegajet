from sim import *
import itertools
S={}
for t in ('code','en'): S[t]=npz(t)
S['tool']=loop('loop3','tool'); S['de']=loop('loop2','de')
def gm(pol,**kw):
    r={t:sim(*S[t],NG[t],pol,**kw) for t in S}
    return np.exp(np.mean([np.log(r[t]["toks"]) for t in S])), r
# oracle
for t,(F,nin,Dd) in S.items():
    pos=nin; end=nin+NG[t]-1; us=0; tk=0
    while pos<end:
        d,c=Dd.get(pos,([],[])); a=0
        while a<len(d) and pos+1+a<len(F) and d[a]==F[pos+1+a]: a+=1
        a=min(a,end-pos-1)
        us+=D+H+C[a]; pos+=1+a; tk+=1+a
    print('oracle(with draft step every round)',t,round(1e6*tk/us,1))
def slot(t1,t2,t3):
    def f(c):
        p=1;n=0
        for m,th in enumerate((t1,t2,t3)):
            if m>=len(c): break
            p*=c[m]
            if p<th: break
            n+=1
        return n+1
    return f
G=[0,.2,.35,.5,.6,.65,.7,.75,.8,.85,.9,.93]
res=sorted(((gm(slot(*x))[0],x) for x in itertools.product(G,G,G)),reverse=True)[:8]
print('per-slot cumulative thresholds (first slot, second, third):',[(round(float(a),1),b) for a,b in res])
for x in (res[0][1],(.8,.8,.8),(.85,.7,.5),(.8,.6,.5),(.75,.6,.6),(.9,.8,.6),(.6,.6,.6)):
    g,r=gm(slot(*x)); print(x, {t:round(r[t]['toks'],1) for t in r}, round(float(g),1))
# copy kmin
for km in (0,3,4,5,6,8):
    g,r=gm(rows_for(.8),copy=km); print('copy kmin',km,{t:(round(r[t]['toks'],1),r[t]['copy']) for t in r},round(float(g),1))
