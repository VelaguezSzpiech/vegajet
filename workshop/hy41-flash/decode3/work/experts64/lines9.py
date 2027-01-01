import sys; sys.path.insert(0,'/srv/dev/projects/hy41-flash/decode3/work/experts64'); sys.argv=['x']
import pairs8 as p; from pairs8 import *
# byte ranges of a block read by each half (one.hip)
H=dict(iq4xs=[[(0,8),(8,72)],[(72,136)]],iq3xxs=[[(0,34),(66,82)],[(34,66),(82,98)]],iq2s=[[(0,18),(34,50),(66,70),(74,78)],[(18,34),(50,66),(70,74),(78,82)]],iq2xxs=[[(0,34)],[(34,66)]],
 iq3s=[[(0,34),(66,70),(74,90),(106,108)],[(34,66),(70,74),(90,106),(108,110)]])
def lines(rng,by,blocks):   # lines a group of 256 rows touches in one read phase, mean over blocks and over 32 expert starts
    tot=0
    for s in range(0,64*32,64):
        for b in range(blocks):
            S=set()
            for r in range(256):
                o=s*0+(r*blocks+b)*by
                for a,z in rng: S.update(range((o+a)//64,(o+z-1)//64+1))
            tot+=len(S)
    return tot/32/blocks/256
W={}
for d,bl in (('up',6),('down',2)):
    for f,h in H.items():
        by_=BY[f]; whole=lines([(0,by_)],by_,bl); two=sum(lines(x,by_,bl) for x in h); W[d,f]=(whole,two); print(d,f,'bytes %d | lines x64 / bytes: whole block %.2f, in two halves %.2f, ratio %.2f'%(by_,whole*64/by_,two*64/by_,two/whole))
LB=np.array([W[r[2],r[3]][0]*64 for r in R])
def fitwith(by_):
    def pt(x):
        a,bw,ld,c0,cs,ct=x; A=B*(v+m+l*ld)*CY*a; M=256*B*by_*60/(bw*842e3); return c0+cs*sz/1000+ct*A+n*(A**8+M**8)**.125,A,M
    r=least_squares(lambda x:(pt(x)[0]-y)[tr]/np.sqrt(y[tr]),[1.1,.7,1.4,2,1,.5],bounds=([.5,.3,.3,0,0,0],[3,4,6,40,8,3])); e=pt(r.x)[0]-y
    return r.x,np.sqrt(np.mean(e[~tr]**2/y[~tr])),np.median(abs(e[~tr])/y[~tr])*100,pt
for nm,b_ in (('bytes',by),('lines',LB)):
    x_,h_,md,_=fitwith(b_); print('%s: held-out %.3f median %.1f %% arith x%.2f bandwidth %.0f GB/s'%(nm,h_,md,x_[0],x_[1]*842))
CARD={('up','iq2xxs',3):-18.0,('down','iq3xxs',3):5.6,('up','iq2s',10):4.0,('down','iq3s',10):9.3,('up','iq3xxs',17):-5.2,('down','iq3s',17):2.4,('up','iq3s',20):2.9,('down','iq4xs',20):-8.7,('up','iq4xs',30):-13.8,('down','iq4xs',30):-8.2}
for nm,b_ in (('bytes',by),('lines',LB)):
    x_,h_,md,pt=fitwith(b_); t,A_,M_=pt(x_); tw=np.array([W[r[2],r[3]][1]/W[r[2],r[3]][0] for r in R]); print('---',nm)
    def mg(M1):
        o1=(A_**8+M1**8)**.125; rows=collections.defaultdict(float); lr=collections.defaultdict(float)
        for key,dd in J.items():
            idx=[dd[c] for c in (8,4,2,1)]; s=240; load=np.zeros(s); at=0
            for i in idx:
                g_=int(G[i]); np.add.at(load,(at+np.arange(g_))%s,o1[i]); at+=g_
            U=np.zeros(60); np.add.at(U,np.arange(s)%60,load); z=x_[3]+x_[4]*24+x_[5]*min(A_[i] for i in idx if G[i])+U.max(); rows[key[2],key[3]]+=z; lr[key[2],key[3],key[1]]+=z
        return rows,lr
    now=collections.defaultdict(float); nl=collections.defaultdict(float)
    for i,q in enumerate(R): now[q[2],q[3]]+=t[i]; nl[q[2],q[3],q[1]]+=t[i]
    r1,l1=mg(M_); r2,l2=mg(M_*tw)
    for k in CARD: print(k,'one, lines once %+.1f %% | lines twice %+.1f %% | CARD %+.1f'%(100*(l1[k]/nl[k]-1),100*(l2[k]/nl[k]-1),CARD[k]))
    print('block saves: once %.0f, twice %.0f'%((sum(now.values())-sum(r1.values()))/u,(sum(now.values())-sum(r2.values()))/u),{k:(round((now[k]-r1[k])/u,1),round((now[k]-r2[k])/u,1)) for k in now})
