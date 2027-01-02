"""volume.py   does the VOLUME of the partial sums explain the card times of diag? One card, 64 rows, medians, mean of both directions: sums64a (diag and v2), heads64a, rows64a. The four gemm_q8 arms of sums64a are another kernel and left out.
Traffic at the second-level cache from the kernel's addresses (DERIVED, upper bound: first-level hits not counted). A tile (64 rows x 32 tokens) of C columns in pieces of q: partials 16384 B a piece (written and read), x 128 B a column, weights 68 B a column (FP32 256)."""
import re,itertools,numpy as np
from scipy.optimize import least_squares,nnls
R='/srv/dev/projects/hy41-flash/'; CYC=1725.; A=37*4/CYC          # us a column of a wave
I={'qa+gate+kv_a window':([(208,3072,512,1),(18,3072,128,1)],30),'qa+gate+kv_a sparse':([(120,3072,512,1),(18,3072,128,1)],12),'q_b window':([(176,1024,256,1)],30),'q_b sparse':([(88,1024,128,1)],11),'values window':([(176,512,128,1)],30),'values sparse':([(88,512,64,1)],11),
 'out window':([(96,5632,512,1)],30),'out sparse':([(96,2816,512,1)],11),'router+rd+sh_gu':([(80,3072,512,1),(16,3072,128,0)],41),'shared down':([(96,512,64,1)],40),'routed up':([(96,1536,256,1)],40),'engram kv':([(480,1536,512,1)],4),'index k':([(4,3072,128,1)],12),'dense gate+up':([(288,3072,512,1)],1),'dense down':([(96,4608,512,1)],1)}
def traffic(parts):
    n=p=x=w=c=0
    for t,C,q,q8 in parts: k=-(-C//q); n+=t*k; p+=t*k*16384/1e6; x+=t*C*128/1e6; w+=t*C*(68 if q8 else 256)/1e6; c+=t*C
    return n,p,x,w,c
D={}
for m in re.finditer(r'^(diag  |sums  ) ?(.+?)\s+forwards\s+([\d.]+)\s+[\d.]+\s+backwards\s+([\d.]+)|^(engine) (.+?)\s+forwards\s+([\d.]+)\s+[\d.]+\s+backwards\s+([\d.]+)',open(R+'plain/work/cards/sums64a.log').read(),re.M):
    g=m.groups(); k=(g[0] or g[4]).strip(); D[k,(g[1] or g[5]).strip()]=(float(g[2] or g[6])+float(g[3] or g[7]))/2
NEW4=('engram kv','index k','dense gate+up','dense down'); Q=[]
for n,(q,l) in I.items(): Q+= [(n,'diag',q,D['diag' if n in NEW4 else 'engine',n],2),(n,'v2',q,D['sums',n],2)]
S={}
for f in ('heads64a','rows64a'):
    for l in open(R+f'split/work/cards/{f}.log'):
        m=re.match(r'(?:A )?(.+?)\s+forwards\s+([\d.]+)\s+[\d.]+\s+backwards\s+([\d.]+)',l)
        if m: S[m[1].strip()]=((float(m[2])+float(m[3]))/2,f)
def add(k,item,p):
    if k in S: Q.append((item,k.split()[-1],p,S[k][0],0 if S[k][1]=='heads64a' else 1))
for q in (1024,512,256,128): add(f'q_b window new {q}','q_b window',[(176,1024,q,1)]); add(f'q_b sparse new {q}','q_b sparse',[(88,1024,q,1)])
for q in (192,128,64): add(f'k_b window new {q}','k_b window',[(352,192,q,1)]); add(f'k_b sparse new {q}','k_b sparse',[(176,192,q,1)])
for q in (512,256,128,64): add(f'v_b window new {q}','values window',[(176,512,q,1)]); add(f'v_b sparse new {q}','values sparse',[(88,512,q,1)]); add(f'shared_down new {q}','shared down',[(96,512,q,1)])
for q in (768,512,256,192,128): add(f'routed_up new {q}','routed up',[(96,1536,q,1)])
for q in (512,256): add(f'out new {q}','out window',[(96,5632,q,1)])
for g,k in ((512,256),(512,128),(256,128)): add(f'qa+gate+kv_a new {g}/{k}','qa+gate+kv_a window',[(208,3072,g,1),(18,3072,k,1)]); add(f'rd+shared+router new {g}/{k}','router+rd+sh_gu',[(80,3072,g,1),(16,3072,k,0)])
y=np.array([q[3] for q in Q]); T=np.array([traffic(q[2]) for q in Q]); L=np.array([max(min(C,q)*A for t,C,q,z in p[2]) for p in Q]); P=np.array([p[4] for p in Q])
HELD=('qa+gate+kv_a window','out sparse','shared down')              # fixed before the fit: both arms (diag, v2) of a large, a middle and a many-pieces product = six arms; their other piece lengths are held back too
held=np.array([q[0] in HELD for q in Q]); six=held&(P==2)
# time = launch (one value for each probe) + max(longest wave, arithmetic over 240 SIMDs) x f + start of a wave x waves/240 + all or some traffic at a rate
def pred(p,T,L,P,vol,rest): return np.array(p[:3])[P]+p[3]*np.maximum(L,T[:,4]*A/240)+p[4]*np.maximum(1,T[:,0]/240)+vol*p[5]*T[:,1]+rest*p[6]*(T[:,2]+T[:,3])
r550=1e6/550/CYC                                                      # us a MB
def fit(m,vol,rest,fixed=None):
    hi=np.array([120,120,120,3,40,30,5.]); lo=np.zeros(7); x0=np.array([30,30,50,1,3,2,.3])
    if fixed is not None: lo[5]=fixed*.999; hi[5]=fixed*1.001; x0[5]=fixed
    return least_squares(lambda p: pred(p,T[m],L[m],P[m],vol,rest)/y[m]-1,x0,bounds=(lo,hi),loss='soft_l1',f_scale=.05).x
if __name__=='__main__':
    print('TRAFFIC a launch (DERIVED)          waves | partials  x  weights, MB | partials at 550 B a cycle: us, us a token | card, us'); tot=0
    for n,(q,l) in I.items():
        w,p,x,g,c=traffic(q); tot+=p*r550*l/64; print(f'{n:20} {w:14} | {p:7.1f} {x:6.1f} {g:6.1f}          | {p*r550:6.1f} {p*r550*l/64:6.1f}   | {D["diag" if n in NEW4 else "engine",n]:6.1f}')
    print(f'all partial sums at 550 B a cycle: {tot:.0f} us a token (DERIVED), the most that a form without any could save if nothing else ran meanwhile')
    print(f'\nFIT on {(~held).sum()} arms, {held.sum()} held back, of them the six of sums64a')
    for nm,v,r,fx in (('no volume',0,0,None),('volume at 550',1,0,r550),('volume free',1,0,None),('x and weights free',0,1,None),('both free',1,1,None)):
        p=fit(~held,v,r,fx); a=pred(p,T,L,P,v,r)/y-1
        print(f'{nm:20} launch {p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f} arithmetic x{p[3]:.2f} wave start {p[4]:.1f}'+(f' partials {p[5]:.2f} us/MB ({1e6/max(p[5],1e-9)/CYC:.0f} B/cycle)' if v else '')+(f' x+w {p[6]:.2f}' if r else '')+f' | fitted {abs(a[~held]).mean()*100:.1f} % | held six {abs(a[six]).mean()*100:.1f} %:',' '.join(f'{100*v_:+.0f}' for v_ in a[six]))
    print('\nSAME PRODUCT, OTHER PIECE LENGTH: change of the volume at 550 against the change on the card, us (longest piece to each shorter one)')
    for n in dict.fromkeys(q[0] for q in Q):
        z=sorted([(T[i,1],y[i],Q[i][1]) for i in range(len(Q)) if Q[i][0]==n and P[i]<2]); 
        if len(z)>1: print(f'  {n:20}',' | '.join(f'{c}: {(v-z[0][0])*r550:+.1f} volume, {t-z[0][1]:+.1f} card' for v,t,c in z[1:]))
