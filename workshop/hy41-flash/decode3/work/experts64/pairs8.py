# pairs8.py   staircase model: a launch ends with its fullest unit. Groups are laid on the 60 units as the kernels do (stride 240 / 360, group i on unit i mod 60). Then pairs of classes in one launch. DERIVED
import collections,sys
from fit6 import *
import trace5
VG={}
for li in open('vgpr.txt'):
    q=li.split()
    if len(q)==2: VG[q[0].strip("'")]=int(q[1])
fmt=[r[3] for r in R]
def load(G,st,k=60):       # number of groups on the fullest unit, all rounds
    return np.ceil(G/k)
n=np.maximum(load(G,st),1)
def parts(x,n_,v_=v,sz_=sz):
    a,bw,ld,c0,cs,ct=x; A=B*(v_+m+l*ld)*CY*a; M=256*B*by*60/(bw*842e3); return c0+0*A,cs*sz_/1000,ct*A,n_*(A**8+M**8)**.125
tr=lay%3!=2; r=least_squares(lambda x:(sum(parts(x,n))-y)[tr]/np.sqrt(y[tr]),[1.1,.7,1.4,2,1,.5],bounds=([.5,.3,.3,0,0,0],[3,4,6,40,8,3])); x=r.x; e=sum(parts(x,n))-y
print('staircase: held-out %.3f, median %.1f %% | arith x%.2f mem %.0f GB/s lds %.2f const %.1f us, %.2f us/KB, %.2f waves'%(np.sqrt(np.mean(e[~tr]**2/y[~tr])),np.median(abs(e[~tr])/y[~tr])*100,x[0],x[1]*842,*x[2:]))
P=parts(x,n); even=parts(x,G/60)[3]; u=768.
print('measured %.0f = fixed %.0f + code %.0f + last wave %.0f + rounds if even %.0f + fullest unit %.0f'%(y.sum()/u,P[0].sum()/u,P[1].sum()/u,P[2].sum()/u,even.sum()/u,(P[3]-even).sum()/u))
a,bw,ld,c0,cs,ct=x; A=B*(v+m+l*ld)*CY*a; M=256*B*by*60/(bw*842e3); one=(A**8+M**8)**.125
J=collections.defaultdict(dict)
for i,q in enumerate(R): J[q[0],q[1],q[2],q[3]][q[4]]=i
def merged(cl,mode):       # classes of one launch, big ones first; chains of stride st; mode 'plain' or 'level' (small groups first to the chains with fewer big ones)
    tot=0.; rows=collections.defaultdict(float)
    for key,d in J.items():
        idx=[d[c] for c in cl]; s=int(st[idx[0]]); load=np.zeros(s); at=0
        for i in idx:
            g_=int(G[i])
            if not g_: continue
            if mode=='level':
                for _ in range(g_ // s + 1):
                    k=min(g_,s); 
                    if k<=0: break
                    o=np.argsort(load,kind='stable')[:k]; load[o]+=one[i]; g_-=k
            else: np.add.at(load,(at+np.arange(g_))%s,one[i]); at+=g_
        U=np.zeros(60); np.add.at(U,np.arange(s)%60,load); last=ct*min(A[i] for i in idx if G[i]) if any(G[i] for i in idx) else 0
        z=c0+cs*sum(sz[i] for i in idx)/1000+last+U.max(); tot+=z; rows[key[2],key[3]]+=z
    return tot/u,rows
if __name__=='__main__':
    sep={c:sum((P[0]+P[1]+P[2]+P[3])[T==c])/u for c in (8,4,2,1)}; print('separate launches, model:',{k:round(z,1) for k,z in sep.items()},'sum %.0f'%sum(sep.values()))
    for gr in (((8,1),(4,2)),((8,2),(4,1)),((8,),(4,2,1)),((8,4,2,1),)):
        for mode in ('plain','level'):
            q=[merged(c,mode)[0] for c in gr]; print('  %-28s %-6s %.0f, saves %.0f'%(' + '.join(''.join(map(str,c)) for c in gr),mode,sum(q),sum(sep.values())-sum(q)))
    rs=collections.defaultdict(float)
    for i,q in enumerate(R): rs[q[2],q[3]]+=sum(p[i] for p in P)/u
    w1,w2=merged((8,1),'level')[1],merged((4,2),'level')[1]; print('  by form, 8+1 and 4+2, level:',' '.join('%s %s %.0f'%(*k,rs[k]-(w1[k]+w2[k])/u) for k in sorted(rs)))
