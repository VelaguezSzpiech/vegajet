"""fit.py   where does vj_hy41_pre_diag wait? Card times (heads64a, rows64a: median, mean of both directions, 64 rows) against  T = O + waves in turn x (s + rounds x max(L, arithmetic of the waves on a SIMD)) + join rounds x J.
a: arithmetic of a column (32 products, unpack, loads) 37 instructions x 4 cycles at 1725 MHz."""
import re,itertools,numpy as np
from scipy.optimize import least_squares
R='/srv/dev/projects/hy41-flash/split/work/cards/'; A=37*4/1725.
def rows(f):
    o={}
    for l in open(R+f):
        m=re.match(r'(?:A )?(.+?)\s+forwards\s+([\d.]+)\s+([\d.]+)\s+backwards\s+([\d.]+)\s+([\d.]+)',l)
        if m: o[m[1].strip()]=((float(m[2])+float(m[4]))/2,(float(m[3])+float(m[5]))/2)
    return o
D={**rows('heads64a.log'),**rows('rows64a.log')}; X=[]
def add(k,parts): 
    if k in D: X.append((k,parts,*D[k]))
c=lambda a,b:-(-a//b)
for p in (1024,512,256,128): add(f'q_b window new {p}',[(176,1024,p)]); add(f'q_b sparse new {p}',[(88,1024,p)])
for p in (192,128,64): add(f'k_b window new {p}',[(352,192,p)]); add(f'k_b sparse new {p}',[(176,192,p)])
for p in (512,256,128,64): add(f'v_b window new {p}',[(176,512,p)]); add(f'v_b sparse new {p}',[(88,512,p)]); add(f'shared_down new {p}',[(96,512,p)])
for p in (768,512,256,192,128): add(f'routed_up new {p}',[(96,1536,p)])
for p in (512,256): add(f'out new {p}',[(96,5632,p)])
for g,k in ((512,256),(512,128),(256,128)): add(f'qa+gate+kv_a new {g}/{k}',[(208,3072,g),(18,3072,k)])
for g,k in ((512,256),(512,128),(256,128)): add(f'rd+shared+router new {g}/{k}',[(80,3072,g),(16,3072,k)])
def model(p,parts,two=0,fastjoin=0,split=0):
    O,L,s,J=p; W=sum(t*c(C,q) for t,C,q in parts); n=min(3.,max(1.,W/240)); work=sum(t*c(C,q)*(s+min(C,q)/8*max(L/(2 if two else 1),8*A*n)) for t,C,q in parts); longest=max(s+min(C,q)/8*max(L/(2 if two else 1),8*A*n) for _,C,q in parts)
    j=max(2*(c(C,q)+1) for _,C,q in parts if c(C,q)>0); jr=j if not fastjoin else max(2,j/3)
    return O+max(work/(240*n),longest)+jr*J
H=set(rows('heads64a.log')); X=[(n,q,m,f,0 if n in H else 1) for n,q,m,f in X]
# the same launches inside the engine, trace64a (median, no overhead of a probe)
X+=[('trace values window 256',[(176,512,256)],87.2,0,2),('trace routed up 256',[(96,1536,256)],97.8,0,2),('trace shared down 128',[(96,512,128)],67.7,0,2),('trace q_b window 256',[(176,1024,256)],109.0,0,2),('trace out window',[(96,5632,512)],265.4,0,2),('trace router',[(80,3072,512),(16,3072,128)],220.6,0,2)]
y=np.array([x[2] for x in X]); N=len(X)
def full(p,x,**k): return p[5 if x[4]==1 else 4 if x[4]==0 else 0]*(x[4]<2)+(p[0] if x[4]==2 else 0)+model([0,*p[1:4]],x[1],**k)
def fit(lo,hi):
    r=min((least_squares(lambda p: np.array([full(p,x) for x in X])/y-1,np.clip(p0,np.array(lo)+1e-6,np.array(hi)-1e-7),bounds=(lo,hi),loss='soft_l1',f_scale=.05) for p0 in itertools.product((5,),(.7,1.4,2.2),(3,10),(.1,.8),(25,),(15,))),key=lambda r:r.cost); return r
# the other explanation (split NOTES 332): cost by the volume of the partial sums, 8192 bytes a wave, instead of rounds of the adding-up
MB=np.array([sum(t*c(C,q) for t,C,q in x[1])*8192/1e6 for x in X])
for nm,lo,hi in (('volume, no rounds',[0,0,0,0,0,0,0],[20,4,40,1e-5,60,60,30]),('rounds, no volume',[0]*7,[20,4,40,4,60,60,1e-5]),('both',[0]*7,[20,4,40,4,60,60,30])):
    r=min((least_squares(lambda p: (np.array([full(p,x) for x in X])+p[6]*MB)/y-1,np.clip((5,a,b,d,25,15,g),np.array(lo)+1e-7,np.array(hi)-1e-7),bounds=(lo,hi),loss='soft_l1',f_scale=.05) for a,b,d,g in itertools.product((.7,1.4),(3,10),(.1,.8),(1,5))),key=lambda r:r.cost)
    e=(np.array([full(r.x,x) for x in X])+r.x[6]*MB)/y-1; print(f'{nm:20} adding-up round {r.x[3]:.2f} us, wave start {r.x[2]:.1f}, {r.x[6]:.2f} us per MB | mean error {abs(e).mean()*100:.1f} %, cost {r.cost:.4f}')
z=1e-5; best=None
for nm,lo,hi in (('all free',[0,0,0,0,0,0],[20,4,40,4,60,60]),('adding-up costs nothing',[0,0,0,0,0,0],[20,4,40,z,60,60]),('reads never wait',[0,0,0,0,0,0],[20,z,40,4,60,60]),('neither',[0,0,0,0,0,0],[20,z,40,z,60,60])):
    r=fit(lo,hi); e=np.array([full(r.x,x) for x in X])/y-1; print(f'{nm:24} launch {r.x[0]:.1f}, read round {r.x[1]:.2f}, wave start {r.x[2]:.1f}, adding-up round {r.x[3]:.2f}, probes {r.x[4]:.0f} / {r.x[5]:.0f} us | mean error {abs(e).mean()*100:.1f} %, worst {abs(e).max()*100:.0f} %, cost {r.cost:.4f}')
    if best is None: best=r; P=r.x
# leave-one-shape-out: how far do the two causes move?
g=[x[0].split(' new')[0] for x in X]; al=X; ya=y; V=[]
for q in sorted(set(g)):
    X=[x for x,h in zip(al,g) if h!=q]; y=np.array([x[2] for x in X]); V.append(fit([0]*6,[20,4,40,4,60,60]).x)
V=np.array(V); print('without one shape each: read round %.2f to %.2f, adding-up round %.2f to %.2f us'%(V[:,1].min(),V[:,1].max(),V[:,3].min(),V[:,3].max())); X=al; y=ya
def S(p):
    t=np.zeros(3)
    for n,q,l in E0:
        v=[model([0,*p[1:4]],q,a,b) for a,b in ((0,0),(1,0),(0,1),(1,1))]; t+=[(v[0]-w)*l/64 for w in v[1:]]
    return t
E0=[('qa+gate+kv_a',[(208,3072,512),(18,3072,128)],30),('  sparse',[(120,3072,512),(18,3072,128)],12),('router+rd+sh',[(80,3072,512),(16,3072,128)],41),('out',[(96,5632,512)],30),('  sparse',[(96,2816,512)],12),('shared down',[(96,512,64)],41),('routed up',[(96,1536,256)],41),('q_b',[(176,1024,256)],30),('  sparse',[(88,1024,128)],12),('values',[(176,512,128)],30),('  sparse',[(88,512,64)],12)]
print('saved, us a token, two rounds | adding-up | both: best',np.round(S(P)),' range over the fits',np.round(np.array([S(p) for p in V]).min(0)),np.round(np.array([S(p) for p in V]).max(0)))
P=[0,*P[1:4]]
t=np.zeros(3)
print('forecast, exact pieces, us a launch: today | two rounds | joined adding-up | both ; us a token saved')
for n,q,l in E0:
    v=[model(P,q),model(P,q,two=1),model(P,q,fastjoin=1),model(P,q,1,1)]; s=np.array([(v[0]-w)*l/64 for w in v[1:]]); t+=s; print(f'{n:14}',' '.join(f'{w:7.1f}' for w in v),'  ',' '.join(f'{w:6.1f}' for w in s))
print('sum',np.round(t,1))
