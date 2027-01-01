import json,itertools
D=json.load(open('conf.json')); M=lambda v:sum(v)/max(1,len(v))
print('calibration: slots where all earlier drafts were right: mean confidence, real hit rate, count')
for j in range(5):
    r=[(c[j],a>j) for d in D.values() for c,a in zip(d['conf'],d['acc']) if a>=j]; print(j+1,round(M([x for x,_ in r]),3),round(M([y for _,y in r]),3),len(r))
V=[None,15.2,23.4,27.0,32.2,35.4,38.5]; B=2.7   # MEASURED at 16 (five rows ESTIMATE); draft + commit ESTIMATE
def sim(d,pick):
    n=t=0
    for c,a in zip(d['conf'],d['acc']): k=pick(c); n+=1+min(a,k); t+=B+V[k+1]
    return 1000*n/t
def cum(c,mode):
    q=1;o=[]
    for x in c:
        q=q*x if mode=='prod' else min(q,x); o.append(q)
    return o
def ratio(mode): return lambda c:max(range(6),key=lambda k:(1+sum(cum(c,mode)[:k]))/(B+V[k+1]))
def lam(mode,l): return lambda c:max(range(6),key=lambda k:1+sum(cum(c,mode)[:k])-l*V[k+1])
def selfl(d,mode):
    l=.066
    for _ in range(30): l=sim(d,lam(mode,l))/1000
    return l*1000
print('ESTIMATE tok/s; plain 66.2'); print('text','fixed 1..5','| ratio product | ratio cumulative | rate rule product | rate rule cumulative | oracle')
for n,d in D.items():
    orc=.07
    for _ in range(30): orc=(lambda l:sum(1+min(a,max(range(6),key=lambda k:1+min(a,k)-l*V[k+1])) for a in d['acc'])/sum(B+V[max(range(6),key=lambda k:1+min(a,k)-l*V[k+1])+1] for a in d['acc']))(orc)
    print(n,[round(sim(d,lambda c,k=k:k),1) for k in range(1,6)],*[round(x,1) for x in (sim(d,ratio('prod')),sim(d,ratio('min')),selfl(d,'prod'),selfl(d,'min'),orc*1000)])
import math
L=lambda p:math.log(max(1e-4,min(1-1e-4,p))/(1-max(1e-4,min(1-1e-4,p))))
def fit(ds):
    pts=[(L(c[j]),a>j) for d in ds for c,a in zip(d['conf'],d['acc']) for j in range(5) if a>=j]; a,b=0.,1.
    for _ in range(4000):
        ga=gb=0
        for x,y in pts: e=(1/(1+math.exp(-a-b*x)))-y; ga+=e; gb+=e*x
        a-=ga/len(pts); b-=.2*gb/len(pts)
    return a,b
print('calibrated p = sigmoid(a + b logit(conf)), fitted on the OTHER three texts')
for n,d in D.items():
    a,b=fit([D[m] for m in D if m!=n]); cal=lambda c:[1/(1+math.exp(-a-b*L(x))) for x in c]
    e={'conf':[cal(c) for c in d['conf']],'acc':d['acc']}
    print(n,'a %.2f b %.2f'%(a,b),'ratio %.1f'%sim(e,ratio('prod')),'rate rule %.1f'%selfl(e,'prod'),'uncalibrated ratio %.1f'%sim(d,ratio('prod')),'depths used',[sum(ratio('prod')(c)==k for c in e['conf']) for k in range(6)])
print('all four: a %.3f b %.3f'%fit(list(D.values())))
