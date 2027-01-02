"""rank.py: what the prompt spends outside Q5_K and expert products (fa24.tsv). Per phase the card with the least idle time is the critical one; its time by kernel, launches, empty time between launches."""
import sys
sys.path.insert(0,'.')
from check_trace import read,split
from collections import defaultdict
L=read(open('fa24.tsv'));T=defaultdict(float);N=defaultdict(int);tot=0
for s,q in L.items():
    m=q['m']
    for (ph,t),(_,u) in zip(m,m[1:]):
        r=min(range(3),key=lambda r:split(q,r,t,u)[3]);tot+=u-t
        o=split(q,r,t,u);T[ph,'~only second queue']+=o[2];T[ph,'~idle']+=o[3]
        for n,a,b in q['P',r]:
            a,b=max(a,t),min(b,u)
            if b>a:T[ph,n]+=b-a;N[ph,n]+=1
print('window %.0f, sum %.0f ms'%(tot/1e3,sum(T.values())/1e3))
for ph in('begin','index','attention','router','experts'):
    print(ph,'%.0f'%(sum(v for k,v in T.items() if k[0]==ph)/1e3));
    for k,v in sorted(T.items(),key=lambda x:-x[1]):
        if k[0]==ph and v>1500:print('   %-20s %6.1f ms %4d'%(k[1],v/1e3,N[k]))
K=defaultdict(float);C=defaultdict(int)
for k,v in T.items():K[k[1]]+=v/1e3;C[k[1]]+=N[k]
print('all:',', '.join('%s %.0f/%d'%(k,v,C[k]) for k,v in sorted(K.items(),key=lambda x:-x[1]) if v>1))
