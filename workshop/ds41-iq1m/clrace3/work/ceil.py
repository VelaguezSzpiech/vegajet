"""Ceiling on today's drafts and measured step costs. Prose = 6 captures. DP with knowledge of the future = upper bound.
drop f: rows after the first wrong one leave the step at layer fraction f (perfect verdict)."""
import numpy as np,sys
z=np.load('../../clprose/work/cache/all16.npz'); T={}
for k in z.files: n,f=k.split('/'); T.setdefault(n,{})[f]=z[k]
PROSE=[f'prose{i}' for i in range(1,7)]; CODE=[f'code{i}' for i in range(1,7)]
def acc(t): return np.cumprod(t['lin_id'][:,:,0]==t['ids'][t['a'][:,None]+np.arange(1,6)],1).sum(1)
A={n:acc(t) for n,t in T.items()}
# c8 log prose_p512 arm skip: target without Engram + Engram wait, draft enqueue+wait, commit
V8=[0,11.55,19.26,22.58,26.90,31.40,31.36]; B8=2.615; C8=.958
def orc(ac,V,B,C,drop=None,cap=5):
    n=len(ac); f=np.zeros(n+7)
    for i in range(n-1,-1,-1):
        best=V[1]+C+f[i+1]
        for k in range(1,cap+1):
            g=1+min(k,ac[i]); c=V[k+1] if drop is None else drop*V[k+1]+(1-drop)*V[g]
            best=min(best,B+C+c+f[min(n,i+g)])
        f[i]=best
    return n,f[0]
def fixed(ac,V,B,C,k,drop=None):
    i=ms=0
    while i<len(ac):
        g=1+min(k,ac[i]); ms+=B+C+(V[k+1] if drop is None else drop*V[k+1]+(1-drop)*V[g]); i+=g
    return i,ms
def rate(fn,G): x=[fn(A[p]) for p in G]; return 1000*sum(a for a,_ in x)/sum(b for _,b in x)
if __name__=='__main__':
    s=12*(V8[1]+C8)+19*(V8[1]+B8+C8)+sum(n*(V8[r]+B8+C8) for r,n in ((2,3),(3,4),(4,3),(5,2),(6,4)))
    print('check of the cost model on the c8 step list: %.0f ms, measured %.0f'%(s,95*10.171))
    CV={'today c8':(V8,B8,C8),'draft+commit free':(V8,0,0),'one row -3 ms':([0]+[8.55]+V8[2:],B8,C8),'all steps x0.7':([v*.7 for v in V8],B8,C8),'all steps x0.6':([v*.6 for v in V8],B8,C8),'line 11.5+2.5/row':([0]+[11.5+2.5*i for i in range(6)],B8,C8),'line 6.7+1.7/row':([0]+[6.7+1.7*i for i in range(6)],2.2,.4)}
    print('%-20s %6s %6s %6s | drop at .3 .5 .7 (future known) | fixed5 drop .3 .5'%('prose','plain','D5','future'))
    for n,(V,B,C) in CV.items():
        print('%-20s %6.1f %6.1f %6.1f | %6.1f %6.1f %6.1f | %6.1f %6.1f'%(n,1000/V[1],rate(lambda a:fixed(a,V,B,C,5),PROSE),rate(lambda a:orc(a,V,B,C),PROSE),*[rate(lambda a:orc(a,V,B,C,d),PROSE) for d in (.3,.5,.7)],*[rate(lambda a:fixed(a,V,B,C,5,d),PROSE) for d in (.3,.5)]))
    # common scale of all step costs so that future knowledge / rule factor 0.82 reach 170
    for nm,fac in (('future known',1.),('rule = 0.82 of it',.82)):
        lo,hi=.1,1.
        for _ in range(40):
            m=(lo+hi)/2; r=fac*rate(lambda a:orc(a,[v*m for v in V8],B8*m,C8*m),PROSE); lo,hi=(m,hi) if r>170 else (lo,m)
        print('170 tok/s, %s: all costs x %.2f'%(nm,lo),[round(v*lo,1) for v in V8[1:]])
    print('perfect draft, six rows today: %.0f tok/s'%(6000/(V8[6]+B8+C8)))
