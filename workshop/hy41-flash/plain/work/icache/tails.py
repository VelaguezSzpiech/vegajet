"""tails.py LIST..   which kernels carry a tail after the engine's filter, targets and 4 KB blocks they load, and how many launches of the step do"""
from ic import *
P='/srv/dev-bulk/builds/hy41/plain/icache/'
A=(('base',E+'eng15/pack-base137-down64.txt','base.dump'),('mid',E+'eng15/pack-base137-downsl-gate1-core2-trips2.txt','mid.dump'),('new',E+'eng15/pack-base137-downsl-gate1-core2-trips2-engram2.txt','new.dump'))
T={}
for n,l,d in A:
    it=pack(l); c=collections.Counter(k for _,k,_ in launches(P+d)); T[n]={k:([x for x in nx if x=='self' or x!=k],w,c[k]) for k,w,nx in it if nx}
    b=lambda k,t:sum((SZ[k if x=='self' else x]+4095)//4096 for x in t)
    print('==',n,'launches with a tail',sum(v[2] for v in T[n].values()))
    for k,(t,w,m) in T[n].items(): print('   %-24s x %2d waves %4d%s blocks %d: %s'%(k[8:],m,w,' (all waves)' if w<128 else '',b(k,t),', '.join('%s %d B'%(x.replace('vj_hy41_',''),SZ[k if x=='self' else x]) for x in t)))
