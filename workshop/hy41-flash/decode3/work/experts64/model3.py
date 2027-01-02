# model2.py   round model with unpacking COUNTED from the module (ops.json); fitted: launch, waiting per block and format, one factor on arithmetic
from data import *
import json,heapq,sys
from scipy.optimize import least_squares
O=json.load(open('ops.json')); r=ids(); D=b32(); F=['iq2xxs','iq2s','iq3xxs','iq3s','iq4xs']; CY=4/1725.
VG=dict(iq4xs=(47,40,36,34),iq3s=(52,44,40,38),iq3xxs=(50,42,38,36),iq2s=(47,39,35,33),iq2xxs=(43,35,31,29)); VD=dict(iq4xs=(47,41,36,35),iq3s=(52,45,41,39),iq3xxs=(50,43,39,37))
def ops(f,T): o=O[f'up_{f}_{min(T,8)}']; e=o['mac']+o['valu']+o.get('lds',0)-256*min(T,8); return e+256*T if T<=8 else O[f'up_{f}_8']['valu']+O[f'up_{f}_8'].get('lds',0)+264*T
def unpack(x): return dict(cu=x[0],cd=x[1],p=x[2],l1=x[3],u=x[4],l0=dict(zip(F,x[5:10])))
def lines(f):                                                      # mean number of 64-byte lines a block touches (rows start every blocks*bytes, counted over all rows)
    b=BY[f]; return lambda B: np.mean([((o+b-1)//64-o//64+1) for o in (np.arange(512*B)*b)])
LN={(f,B):lines(f)(B) for f in F for B in (2,6)}
BW=842e3                                                           # MB... bytes per us
def tile(q,f,T,B,k):
    A=B*ops(f,T)*CY*q['u']*k; L=B*(q['l0'][f]+q['l1']*T); M=256*B*LN[(f,B)]*64*k*60/BW; p=q['p']; return (L**p+A**p+M**p)**(1/p)
def cap(f,T,dr): v=(VG if dr=='up' else VD)[f][CL.index(T)] if T<=8 else 64; return min(10,256//((v+3)//4*4))
def rounds(q,f,T,tot,dr,most,cp=None):
    B=6 if dr=='up' else 2; cp=cp or cap(f,T,dr); full,rest=divmod(int(tot),most)
    g=lambda m:0. if m==0 else tile(q,f,T,B,max(1.,m/60)) if m<=60*cp else tile(q,f,T,B,cp)*m/60/cp
    return full*g(most)+g(rest)
C=lambda q,dr:q['cu'] if dr=='up' else q['cd']; MOST=dict(up=240,down=360)
def launch(q,f,T,n,dr,one=False): return C(q,dr)+rounds(q,f,T,n*((2 if one else 4) if dr=='up' else 6),dr,MOST[dr])
def fm(l,dr): return [(df(l),False)] if dr=='down' else [(gf(l),False)] if gf(l)==uf(l) else [(gf(l),True),(uf(l),True)]
def layer(q,l,dr,ns): return sum(launch(q,f,T,n,dr,o) for f,o in fm(l,dr) for T,n in zip(CL,ns))
TI={N:{l:[tiles(counts(r,l,p,N)) for p in range(0,1280,N)] for l in range(1,42)} for N in (32,64,128)}
def mean(q,l,dr,N,sub=1): return np.mean([layer(q,l,dr,s) for s in TI[N][l][::sub]])
def res(x,held):
    q=unpack(x); e=[mean(q,l,dr,32,4)/np.mean([D[(dr,l,c)] for c in range(3)])-1 for l in range(1,42) if not(held and l%3==2) for dr in ('up','down')]
    return np.array(e+[(launch(q,'iq4xs',T,n,dr)/((a+b)/2)-1)*2 for N,dr,T,n,a,b in ONE if not(held and N==128)])
def fit(held): return least_squares(lambda x:res(x,held),np.array([10,10,2.,1.,1.1]+[8.]*5),bounds=([0,0,1,0,1]+[0]*5,[60,60,8,10,2]+[40]*5)).x
def t16(q,l,dr,p,N=64):
    g=tiles(counts(r,l,p,N),True); d=0
    for f,o in fm(l,dr): per=(2 if o else 4) if dr=='up' else 6; d+=C(q,dr)+rounds(q,f,16,g[0]*per,dr,MOST[dr],4)+launch(q,f,8,g[1],dr,o)-launch(q,f,8,2*g[0]+g[1],dr,o)
    return d
def joined(q,l,dr,ns,groups=None,cp=None):
    """idea A: all classes (and both formats of layer 15) in one launch, largest tiles first, work from one list; unit by unit"""
    B=6 if dr=='up' else 2; W=[(f,T) for f,o in fm(l,dr) for T,n in zip(CL,ns) for _ in range(int(n)*((2 if o else 4) if dr=='up' else 6))]; W.sort(key=lambda w:-ops(*w))
    cp=cp or min(cap(f,8,dr) for f,_ in fm(l,dr)); G=min(groups or MOST[dr],60*cp); it=iter(W); un=[[] for _ in range(60)]; t=0.
    for i in range(G):
        w=next(it,None)
        if w: un[i%60].append([w,1.])
    now=[0.]*60; ev=[]
    def nxt(c):
        if un[c]: k=len(un[c]); heapq.heappush(ev,(now[c]+min(x[1]*tile(q,x[0][0],x[0][1],B,k) for x in un[c]),c))
    for c in range(60): nxt(c)
    while ev:
        t,c=heapq.heappop(ev); k=len(un[c]); dt=t-now[c]; now[c]=t; keep=[]
        for x in un[c]:
            x[1]-=dt/tile(q,x[0][0],x[0][1],B,k)
            if x[1]>1e-9: keep.append(x)
            else:
                w=next(it,None)
                if w: keep.append([w,1.])
        un[c]=keep; nxt(c)
    return C(q,dr)+t
if __name__=='__main__':
    for held in (True,False):
        x=fit(held); np.save(f'x3_{int(held)}.npy',x); q=unpack(x); print('HELD (no 128-row launches, no layer 2,5,8..)' if held else 'ALL',{k:(round(v,2) if not isinstance(v,dict) else {a:round(b,1) for a,b in v.items()}) for k,v in q.items()})
        print('  one-card, model/measured:',' '.join(f'{N}{dr[0]}{T}:{launch(q,"iq4xs",T,n,dr)/((a+b)/2):.2f}' for N,dr,T,n,a,b in ONE))
        for dr in ('up','down'): e=np.array([mean(q,l,dr,32)/np.mean([D[(dr,l,c)] for c in range(3)])-1 for l in range(1,42)]); print(f'  32 rows {dr}: mean {e.mean()*100:+.1f} %, largest {abs(e).max()*100:.1f}; left-out layers mean {abs(e[1::3]).mean()*100:.1f}, largest {abs(e[1::3]).max()*100:.1f}')
        a=[sum(t16(q,l,d,p) for l in range(1,42) for p in range(0,384,64))/384 for d in ('up','down')]; print('  tiles16 %+.0f %+.0f = %+.0f (MEASURED +135)'%(*a,sum(a)))
        for lo,hi in ((0,384),(1152,1280)):
            I=range(lo//64,hi//64); S=lambda g:{d:sum(g(l,d,TI[64][l][i]) for l in range(1,42) for i in I)/(hi-lo) for d in ('up','down')}
            now=S(lambda l,d,s:layer(q,l,d,s)); jo=S(lambda l,d,s:joined(q,l,d,s)); q2=dict(q,l0=dict.fromkeys(F,q['l0']['iq4xs'])); wide=S(lambda l,d,s:layer(q2,l,d,s)); both=S(lambda l,d,s:joined(q2,l,d,s))
            print(f'  64 rows, pos {lo}..{hi-1}, us a token:',' | '.join(f'{n} up {v["up"]:.0f} down {v["down"]:.0f} sum {sum(v.values()):.0f}' for n,v in (('today',now),('A one launch',jo),('B wide loads',wide),('A+B',both))))
