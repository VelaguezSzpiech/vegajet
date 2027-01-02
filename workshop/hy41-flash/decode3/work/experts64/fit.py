# fit.py   round model of the expert launches, fitted on MEASURED launches, checked on launches left out
from data import *
from scipy.optimize import least_squares
import sys
r=ids(); D=b32(); F=['iq2xxs','iq2s','iq3xxs','iq3s','iq4xs']; MAC=256*4/1725.   # us of one SIMD for one block, 64 rows, one token
VG=dict(iq4xs=(47,40,36,34),iq3s=(52,44,40,38),iq3xxs=(50,42,38,36),iq2s=(47,39,35,33),iq2xxs=(43,35,31,29)); VD=dict(iq4xs=(47,41,36,35),iq3s=(52,45,41,39),iq3xxs=(50,43,39,37))
def unpack(x):
    q=dict(c0=x[0],p=x[1],l1=x[2],cd=x[3]); q['a0']=dict(zip(F,x[4:9])); q['l0']=dict(zip(F,x[9:14])); return q
def tile(q,f,T,B,k):
    A=B*(q['a0'][f]+MAC*T)*k; L=B*(q['l0'][f]+q['l1']*T); p=q['p']; return (L**p+A**p)**(1/p)
def launch(q,f,T,n,dr,one=False):
    B,per,most=(6,2 if one else 4,240) if dr=='up' else (2,6,360)
    v=(VG if dr=='up' else VD)[f][CL.index(T)]; cap=min(10,256//((v+3)//4*4)); tot=n*per; c=q['c0'] if dr=='up' else q['cd']
    s=min(most,CAPN[T]*per); full,rest=divmod(tot,s); g=lambda m:0. if m==0 else (tile(q,f,T,B,max(1.,m/60)) if m<=60*cap else tile(q,f,T,B,cap)*m/60/cap)
    return c+full*g(s)+g(rest)
CAPN={8:10**6,4:10**6,2:10**6,1:10**6}
def layer(q,l,dr,ns):
    if dr=='down': return sum(launch(q,df(l),T,n,dr) for T,n in zip(CL,ns))
    if gf(l)==uf(l): return sum(launch(q,gf(l),T,n,dr) for T,n in zip(CL,ns))
    return sum(launch(q,f,T,n,dr,True) for f in (gf(l),uf(l)) for T,n in zip(CL,ns))
TI={N:{l:[tiles(counts(r,l,p,N)) for p in range(0,1280,N)] for l in range(1,42)} for N in (32,64,128)}
def mean(q,l,dr,N,sub=1): S=TI[N][l][::sub]; return np.mean([layer(q,l,dr,s) for s in S])
def res(x,one=True,b=True,out=(),N1=(64,128)):
    q=unpack(x); e=[]
    if b:
        for l in range(1,42):
            if l in out: continue
            for dr in ('up','down'): e.append((mean(q,l,dr,32,4)/np.mean([D[(dr,l,c)] for c in range(3)])-1))
    if one:
        for N,dr,T,n,u0,u2 in ONE:
            if N in N1: e.append((launch(q,'iq4xs',T,n,dr)/((u0+u2)/2)-1)*2)
    return np.array(e)
x0=np.array([8,2.,1.,8]+[2.]*5+[8.]*5); lo=[0,1,0,0]+[0]*10; hi=[60,8,10,60]+[10]*5+[40]*5
fit=lambda **k: least_squares(lambda x:res(x,**k),x0,bounds=(lo,hi),x_scale=np.maximum(x0,1)).x
def show(x,t):
    q=unpack(x); print(t,{k:(round(v,2) if not isinstance(v,dict) else {a:round(b,2) for a,b in v.items()}) for k,v in q.items()})
if __name__=='__main__':
    h=tuple(range(2,42,3))
    for t,k in (('all',{}),('without the 128-row launches and every third layer',dict(N1=(64,),out=h))):
        x=fit(**k); q=unpack(x); show(x,t); np.save('x_all.npy' if t=='all' else 'x_held.npy',x)
        print('  one-card launches, model/measured:',' '.join(f'{N}{dr[0]}{T}:{launch(q,"iq4xs",T,n,dr)/((a+b)/2):.2f}' for N,dr,T,n,a,b in ONE))
        for dr in ('up','down'):
            e=np.array([mean(q,l,dr,32)/np.mean([D[(dr,l,c)] for c in range(3)])-1 for l in range(1,42)]); ho=[l-1 for l in h]
            print(f'  32 rows, 41 layers {dr}: error mean {e.mean()*100:+.1f} %, largest {abs(e).max()*100:.1f} % ; layers 2,5,8..: {np.abs(e[ho]).mean()*100:.1f} % mean, {abs(e[ho]).max()*100:.1f} worst')
        for N in (32,64,128): print(f'  {N} rows, us a token, 41 layers: up {sum(mean(q,l,"up",N) for l in range(1,42))/N:.0f} down {sum(mean(q,l,"down",N) for l in range(1,42))/N:.0f}')
    print('MEASURED 32 rows, slowest card a layer: up %.0f down %.0f; card 0 %.0f %.0f'%tuple([sum(max(D[(dr,l,c)] for c in range(3)) for l in range(1,42))/32 for dr in ('up','down')]+[sum(D[(dr,l,0)] for l in range(1,42))/32 for dr in ('up','down')]))
