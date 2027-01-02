# Critical path of the 1fe arm, DERIVED: fa24 (traced fa arm, 1,200 rows in 40 layers); layers 20-39 times 384/1200, 8-bit kernels times the ratios measured (dot1) or simulated.
import sys,os
os.chdir('/srv/dev/projects/ds41-iq1m/clpipe/work');sys.path.insert(0,'.')
from check_trace import read,split
from collections import defaultdict
R={'q5k_4096':1/1.46,'q5k_3072':1/2.71,'q5k_3072_cut':1/2.71,'q5k_1280':1/2.85,'q5k_2048':1/2.53,'gu_q5k_k16':1/2.45,'dn_q5k_k16':1/2.5,'gu_q1_0_mix':1/2.48,'gu_iq1s_mix':1/2.43}
L=read(open('fa24.tsv'));T=defaultdict(float);W=defaultdict(float);N=defaultdict(int)
for s,q in L.items():
    m=q['m'];f=1 if s%40<20 else .32
    for (ph,t),(_,u) in zip(m,m[1:]):
        r=min(range(3),key=lambda r:split(q,r,t,u)[3]);o=split(q,r,t,u);W[ph]+=(u-t)*f/1e3
        T[ph,'~second queue']+=o[2]*f/1e3;T[ph,'~idle']+=o[3]*f/1e3
        for n,a,b in q['P',r]:
            a,b=max(a,t),min(b,u);k=n.replace('vj_ds41_tile_','').split('@')[0]
            if b>a: T[ph,k]+=(b-a)*f*R.get(k,1)/1e3;N[ph,k]+=1
meas=dict(begin=202,index=38,attention=376,router=114,experts=561)
for ph in meas:
    v=sorted(((x,k[1]) for k,x in T.items() if k[0]==ph),reverse=True);print('%-9s measured 1fe %4d | derived %4.0f (float scaled %4.0f) |'%(ph,meas[ph],sum(x for x,_ in v),W[ph]),', '.join('%s %.1f'%(k,x) for x,k in v if x>2))
A=defaultdict(float)
for k,x in T.items():A[k[1]]+=x
print('all',', '.join('%s %.0f'%(k,x) for k,x in sorted(A.items(),key=lambda q:-q[1]) if x>4), '| sum %.0f'%sum(A.values()))
