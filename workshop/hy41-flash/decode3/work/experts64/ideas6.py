# ideas6.py   split of the expert time and price of the ideas, model size + wave of fit6.py, memory in bytes or in lines. DERIVED
import collections
from fit6 import *
def lines(b,parts,row): # mean 64-byte lines a block touches, every part of the block counted for itself
    s=0;n=0
    for o in range(0,row*256,b):
        for a,e in parts: s+=(o+e-1)//64-(o+a)//64+1
        n+=1
    return s/n
def LI(f,half): b=BY[f]; return lines(b,[(0,72),(72,136)] if f=='iq4xs' and half else [(0,b)],{136:816}.get(b,b*6))
Lh={f:LI(f,True)*64 for f in BY}; Lw={f:LI(f,False)*64 for f in BY}
print('bytes a block, lines touched:',{f:(BY[f],round(Lh[f]),round(Lw[f])) for f in BY})
fmt=np.array([r[3] for r in R]); tr=lay%3!=2
def mod(x,byv,full=False,v_=None,l_=None,sz_=None):
    a,bw,ld,cs,ct=x; vv=v if v_ is None else v_; ll=l if l_ is None else l_; A=B*(vv+m+ll*ld)*CY*a; Mu=256*B*byv*60/(bw*842e3); f=lambda k:np.where(k>0,((np.maximum(k,1)*A)**8+(np.maximum(k,1)*Mu)**8)**.125,0)
    r=cs*(sz if sz_ is None else sz_)/1000,ct*A,(G//st)*f(st/60)+f((G%st)/60); return r if full else sum(r)
best={}
for nm,byv in (('bytes',by),('lines, halves apart',np.array([Lh[f] for f in fmt])),('mean of both',np.array([(Lh[f]+BY[f])/2 for f in fmt]))):
    r=least_squares(lambda x:(mod(x,byv)-y)[tr]/np.sqrt(y[tr]),[1.1,.7,1.4,1,1],bounds=([.5,.3,.3,0,0],[3,4,6,8,3])); e=mod(r.x,byv)-y; print('%-20s held-out %.3f, median %.1f %% | arith x%.2f mem %.0f GB/s lds %.2f, %.2f us/KB, %.2f waves'%(nm,np.sqrt(np.mean(e[~tr]**2/y[~tr])),np.median(abs(e[~tr])/y[~tr])*100,r.x[0],r.x[1]*842,*r.x[2:])); best[nm]=(np.sqrt(np.mean(e[~tr]**2/y[~tr])),r.x,byv)
k=min(best,key=lambda n:best[n][0]); _,x,byv=best[k]; print('taken:',k); u=768.
code,tail,run=mod(x,byv,True); print('measured %.0f | code %.0f tail %.0f rounds %.0f us a token'%(y.sum()/u,code.sum()/u,tail.sum()/u,run.sum()/u))
a,bw,ld,cs,ct=x
# rounds: products of asked pairs, empty places, unpacking, issue losses, reads above arithmetic, unfilled units
from trace5 import E as EE
real=0
c1=G/60*B*CY; prod=(c1*m).sum()/u; unp=(c1*(v+l)).sum()/u; places=(np.array([r[5] for r in R])*T).sum(); perT=collections.Counter()
want=0
for r in R:
    c=EE[r[0],r[1]]; q=c%8; t=r[4]; want+={8:(c//8*8).sum()+q[q>4].sum(),4:q[(q>2)&(q<5)].sum(),2:q[q==2].sum(),1:q[q==1].sum()}[t]/ (r[5]*t if r[5] else 1)*(G[R.index(r)]/60*B[R.index(r)]*CY*m[R.index(r)])/u
A=B*(v+m+l*ld)*CY*a; iss=(G/60*A).sum()/u-prod-unp; Mu=256*B*byv*60/(bw*842e3); mem=(G/60*((A**8+Mu**8)**.125-A)).sum()/u; unf=run.sum()/u-prod-unp-iss-mem
print('rounds = products asked %.0f + empty places %.0f + unpacking %.0f + issue losses %.0f + reads above arithmetic %.0f + unfilled rounds %.0f'%(want,prod-want,unp,iss,mem,unf))
# ideas
def price(v_,l_,byv_,sz_): return sum(z.sum() for z in mod(x,byv_,True,v_,l_,sz_))/u
base=price(v,l,byv,sz); iq=fmt=='iq4xs'
def join(groups,v_,l_,byv_,sz_):    # groups: classes per launch; one tail of the smallest wave, sums of arithmetic and reads
    A=B*(v_+m+l_*ld)*CY*a; Mu=256*B*byv_*60/(bw*842e3); acc={}
    for i,r in enumerate(R):
        g_=next(j for j,s in enumerate(groups) if r[4] in s); w=acc.setdefault((r[0],r[1],r[2],r[3],g_),[0,0,0,9e9,0]); w[0]+=G[i]/60*A[i]; w[1]+=G[i]/60*Mu[i]; w[2]+=cs*sz_[i]/1000; w[3]=min(w[3],A[i]) if G[i] else w[3]; w[4]=1
    return sum((w[0]**8+w[1]**8)**.125+w[2]+ct*w[3] for w in acc.values() if w[3]<9e9)/u
v2=np.where(iq,v-534+6*0,v); l2=np.where(iq,128*2.,l)        # table: 128 index shifts + 128 reads of two floats; 256 conversions and 512 decode steps... see NOTES
v2=np.where(iq,790-768+128,v); sz2=np.where(iq,sz-3000,sz); whole=np.where(iq&(T<8),byv*np.array([Lw['iq4xs']/Lh['iq4xs']]),byv)
print('base %.0f'%base)
for n,z in (('T table of floats in LDS, IQ4_XS',(v2,np.where(iq,128.,l),byv,sz2)),('W whole block at once, IQ4_XS T<8',(v,l,whole,sz)),('T+W',(v2,np.where(iq,128.,l),whole,sz2))): print('%-36s saves %.0f'%(n,base-price(*z)))
for n,gr in (('pairs 8+1, 4+2',((8,1),(4,2))),('pairs 8, 4+2+1',((8,),(4,2,1))),('A all four',((8,4,2,1),))):
    print('%-36s saves %.0f | with T %.0f'%(n,base-join(gr,v,l,byv,sz),base-join(gr,v2,np.where(iq,128.,l),byv,sz2)))
