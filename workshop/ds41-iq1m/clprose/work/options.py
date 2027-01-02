"""What is each step-cost option worth on the recorded captures? DERIVED replay; costs of the options are ESTIMATES until the card run."""
from oracle import *
b=[0,11.9,19.2,22.5,28.1,32.4,32.7]
O={'base (c0eaeaf9 + dspark v8)':b,
 'flat+live at rows 2..5 (-.25..-.45)':[0,11.9,18.95,22.2,27.7,31.95,32.7],
 'same + mixpair, t3 at rows 2..5':[0,11.9,18.6,21.8,26.8,30.7,32.7],
 'dense 2,3 rows near one-row time (-2,-1.5)':[0,11.9,17.2,21.0,28.1,32.4,32.7],
 'both':[0,11.9,16.6,20.3,26.8,30.7,32.7],
 'one row -1 ms':[0,10.9]+b[2:], 'six rows -3 ms only':b[:6]+[29.7], 'all rows 2..6 -2 ms':[0,11.9]+[x-2 for x in b[2:]]}
print('%-44s %s'%('tok/s','PROSE V3 / S2 / oracle     CODE V3 / S2 / oracle'))
for n,V in O.items():
    c=dict(V=V,B=2.2,C=.35); s='%-44s '%n
    for G in (PROSE,CODE):
        for m in ('V3_CURR','S2_NONLIN'):
            x=[sim(tr[p],dict(c,skip_eng=0.),m) for p in G]; s+='%7.1f'%(1000*sum(a[0] for a in x)/sum(a[1] for a in x))
        x=[orc(A[p],**c) for p in G]; s+='%7.1f    '%(1000*sum(a for a,_ in x)/sum(d for _,d in x))
    print(s,flush=True)
