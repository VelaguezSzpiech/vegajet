# check.py   does the round model give what the cards gave? tiles16, 128-row launches, control law without rounds, dense, heads
import fit as f; from fit import *
from scipy.optimize import least_squares
def t16(q,l,dr,p,N=64):
    g=tiles(counts(r,l,p,N),True); n8=2*g[0]+g[1]
    fm=[(gf(l),True),(uf(l),True)] if dr=='up' and gf(l)!=uf(l) else [((gf(l) if dr=='up' else df(l)),False)]; d=0.
    for F1,one in fm:
        B,per,most=(6,2 if one else 4,240) if dr=='up' else (2,6,360); c=q['c0'] if dr=='up' else q['cd']; tot=g[0]*per
        full,rest=divmod(tot,most); ti=lambda m:0. if m==0 else (tile(q,F1,16,B,max(1,m/60)) if m<=240 else tile(q,F1,16,B,4)*m/240)      # 57 to 64 registers: 4 waves
        d+=c+full*ti(most)+ti(rest)+launch(q,F1,8,g[1],dr,one)-launch(q,F1,8,n8,dr,one)
    return d
for n in ('x_all.npy','x_held.npy'):
    q=unpack(np.load(n)); a=[sum(t16(q,l,d,p) for l in range(1,42) for p in range(0,384,64))/384 for d in ('up','down')]
    print(n,'tiles16, 64 rows, positions 0..383: up %+.0f down %+.0f, sum %+.0f us a token; MEASURED +136 / +133 (with plan v3)'%(a[0],a[1],sum(a)))
# control: us = c + n*(a_f + b_f*T), no rounds, same measurements
def ctrl(x,F1,T,n,dr): i=F.index(F1); u=0 if dr=='up' else 1; return x[u]+n*(x[2+i]+x[7+i]*T)*(4*6 if u==0 else 6*2)/24
def clayer(x,l,dr,s):
    if dr=='down': return sum(ctrl(x,df(l),T,n,dr) for T,n in zip(CL,s))
    return sum((.5 if gf(l)!=uf(l) else 1)*ctrl(x,F1,T,n,dr) + (0 if gf(l)==uf(l) else x[0]*.5) for F1 in {gf(l),uf(l)} for T,n in zip(CL,s))
def cres(x,held):
    e=[np.mean([clayer(x,l,dr,s) for s in TI[32][l][::4]])/np.mean([D[(dr,l,c)] for c in range(3)])-1 for l in range(1,42) if not(held and l%3==2) for dr in ('up','down')]
    return np.array(e+[(ctrl(x,'iq4xs',T,n,dr)/((a+b)/2)-1)*2 for N,dr,T,n,a,b in ONE if not(held and N==128)])
x=least_squares(lambda x:cres(x,True),np.array([10,10]+[1.]*5+[.4]*5),bounds=([0]*12,[np.inf]*12)).x
print('control without rounds, fitted on the same held set; 128-row launches model/measured:',' '.join(f'{dr[0]}{T}:{ctrl(x,"iq4xs",T,n,dr)/((a+b)/2):.2f}' for N,dr,T,n,a,b in ONE if N==128))
g=[sum(ctrl(x,F1,16,tiles(counts(r,l,p,64),True)[0],dr)-ctrl(x,F1,8,2*tiles(counts(r,l,p,64),True)[0],dr)+x[0 if dr=='up' else 1] for dr,F1 in (('up',gf(l)),('down',df(l)))) for l in range(1,42) for p in range(0,384,64)]
print('control: tiles16 %+.0f us a token (MEASURED +135)'%(sum(g)/384))
