# r128.py   one launch (every block read once) at 128 rows, forecast from trace128a (ffn, way 31). Tiles from the recorded choices with plain's plans: plan_mix in layers without IQ4_XS, plan_keep in the others. DERIVED
import sys,types,collections
import numpy as np
s=open('trace5.py').read().split("if __name__=='__main__':")[0]
s=s.replace('/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt','/srv/dev-bulk/builds/hy41/ffn/engine_trace3/dump-trace128a/trace.txt')
s=s.replace("E[int(q[1]),int(q[2])]=np.bincount(np.array(q[3:],int),minlength=512)","E[int(q[1]),int(q[2])]=[np.bincount(np.array(z,int),minlength=512) for z in (q[3:1027],q[1027:2051])]")
i=s.index('def tiles'); j=s.index('\n',i)
s=s[:i]+'''def tiles(h,keep):
    x,y=h
    if not keep: c=x+y; r=c%8; return {8:int((c//8).sum()+(r>4).sum()),4:int(((r>2)&(r<5)).sum()),2:int((r==2).sum()),1:int((r==1).sum())}
    f=lambda n:np.where((n%8==1)|(n%8==2),n%8,0); p,q=f(x),f(y); n=x+y-p-q; w=p+q; r=n%8
    return {8:int((n//8).sum()+(r>4).sum()),4:int(((r>0)&(r<5)).sum()),2:int((w>>1).sum()),1:int((w&1).sum())}'''+s[j:]
s=s.replace('tiles(E[p,l])[t]','tiles(E[p,l],l in KEEP)[t]').replace('R=[]','KEEP={l for (l,d),f in GF.items() if "iq4xs" in f}\nR=[]',1)
M=types.ModuleType('trace5'); M.__dict__['__name__']='trace5'; exec(compile(s,'trace128','exec'),M.__dict__); sys.modules['trace5']=M
from fit6 import *
R=M.R; u=128.*6; tr=lay%3!=2
print('layers with plan_keep',sorted(M.KEEP)[0],'..',sorted(M.KEEP)[-1],len(M.KEEP),'| launches',len(R),'| us a token MEASURED %.0f, up %.0f, down %.0f'%(y.sum()/u,y[up].sum()/u,y[~up].sum()/u))
cnt=collections.defaultdict(float); us=collections.defaultdict(float)
for i,q in enumerate(R): cnt[q[4]]+=q[5]/(6*40*2); us[q[4]]+=y[i]/u
print('tiles a batch and layer',{k:round(v_) for k,v_ in cnt.items()},'us a token',{k:round(v_) for k,v_ in us.items()})
LF=dict(iq4xs=1.41,iq3s=1.56,iq3xxs=1.63,iq2s=1.76,iq2xxs=1.94); fl=np.array([LF[q[3]] for q in R]); n=np.maximum(np.ceil(G/60),1)
J=collections.defaultdict(dict)
for i,q in enumerate(R): J[q[0],q[1],q[2],q[3]][q[4]]=i
for nm,bb in (('bytes',by),('lines',by*fl)):
    def pt(x): A=B*(v+m+l*x[2])*CY*x[0]; M_=256*B*bb*60/(x[1]*842e3); return x[3]+x[4]*sz/1000+x[5]*A+n*(A**8+M_**8)**.125,A,M_
    x=least_squares(lambda x:(pt(x)[0]-y)[tr]/np.sqrt(y[tr]),[1.1,.7,1.4,2,1,.5],bounds=([.5,.3,.3,0,0,0],[3,4,6,40,8,3])).x; t,A,M_=pt(x); e=abs(t-y)[~tr]/y[~tr]; o1=(A**8+M_**8)**.125; w=(A**-1.)*0+1
    print('--- %s: median error on held-out layers %.1f %%, sum x%.3f, arith x%.2f, %.0f GB/s, %.2f us/KB, %.2f waves'%(nm,np.median(e)*100,t.sum()/y.sum(),x[0],x[1]*842,x[4],x[5]))
    sv=collections.defaultdict(float); td=collections.defaultdict(float)
    for key,d in J.items():
        idx=[d[c] for c in (8,4,2,1)]; load=np.zeros(240); at=0
        for i in idx: g_=int(G[i]); np.add.at(load,(at+np.arange(g_))%240,o1[i]); at+=g_
        U=np.zeros(60); np.add.at(U,np.arange(240)%60,load); z=x[3]+x[4]*24+x[5]*min(A[i] for i in idx if G[i])+U.max()
        k=key[2],key[3]; sv[k]+=(sum(t[i] for i in idx)-z)/u; td[k]+=sum(t[i] for i in idx)/u
    print('one launch saves %.0f us a token, times 0.85 = %.0f |'%(sum(sv.values()),.85*sum(sv.values())),' '.join('%s_%s %.1f (%.0f %%)'%(*k,sv[k],100*sv[k]/td[k]) for k in sorted(sv)))
# robustness: parameters of the 64-row fit (pairs8.py), not fitted to 128 rows
x=[1.11,.62,1.50,0,.98,.70]; A=B*(v+m+l*x[2])*CY*x[0]; M_=256*B*by*60/(x[1]*842e3); o1=(A**8+M_**8)**.125; t=x[4]*sz/1000+x[5]*A+n*o1; s_=0
for key,d in J.items():
    idx=[d[c] for c in (8,4,2,1)]; load=np.zeros(240); at=0
    for i in idx: g_=int(G[i]); np.add.at(load,(at+np.arange(g_))%240,o1[i]); at+=g_
    U=np.zeros(60); np.add.at(U,np.arange(240)%60,load); s_+=(sum(t[i] for i in idx)-(x[4]*24+x[5]*min(A[i] for i in idx if G[i])+U.max()))/u
print('--- parameters of 64 rows: sum x%.3f of measured, median error %.1f %%, one launch saves %.0f, times 0.85 = %.0f'%(t.sum()/y.sum(),np.median(abs(t-y)/y)*100,s_,.85*s_))
