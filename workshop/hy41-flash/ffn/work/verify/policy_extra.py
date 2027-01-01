#!/usr/bin/env python3
"""Additions to policy.py: (1) C(k) needed for 250 tok/s with the first k-1 drafts always sent, k to 8; (2) simple rules for the loop; (3) matching on the two card texts own and long; (4) rounds with a long match."""
import re, policy as p, numpy as np
from policy import *
T=load(); dr=DRAFT+HOST
print('1. drafts always sent, C(k) needed for 250 tok/s = 4 ms x tokens per round - draft 1.53 ms (k > 4: the draft step for more than 3 drafts is NOT built, its time taken as equal)')
print('| text | '+' | '.join(f'k={k}' for k in range(2,9))+' |')
for n,x in T.items():
    v=[]
    for k in range(2,9): t,m,r,c=play([x],lambda x,a,k=k:('d',k-1),{i:1. for i in range(1,9)},0); v.append(f'{4*t/r-dr:.1f} ({t/r:.2f})')
    print(f'| {n} | '+' | '.join(v)+' |')
print('\n2. rules without any fit: rows k = argmax 1 + sum of products of conf - k-cost C(k)/T0, T0 = ms per token aimed at; plain step for k = 1')
def raw(C,T0,cal=None):
    c=np.array([p.PLAIN0]+[C[i] for i in (2,3,4)])/T0
    return lambda x,a:('d',int((np.concatenate([[1],1+np.cumsum(np.cumprod(x.conf[a][:3]) if cal is None else reach(cal,x.conf[a]))])-c).argmax()))
for name in ('today','plan 15.3','floor x 1.5'):
    C=CURVES[name][0]; p.PLAIN0=C[1]; print(name)
    f=lambda ch:[1e3*r[0]/r[1] for r in (play([x],ch,C,dr) for x in T.values())]
    hm=lambda v:4/sum(1/i for i in v)
    for th in (.45,.6,.7,.8,.9): v=f(thr(th)); print(f'  threshold {th}:',[round(i) for i in v],round(hm(v),1))
    for T0 in (4,5,6,6.5,7,7.5): v=f(raw(C,T0)); print(f'  gain rule, raw conf, T0 {T0}:',[round(i) for i in v],round(hm(v),1))
w,M=fit(list(T.values())); print('\nfit on all four: P(right | before right) = logistic(%.2f + %.2f logit(conf))'%tuple(w))
print('match table P(run >= 1..7) by length class 1, 2, 3-4, 5-7, 8+:'); print(np.round(M[1:,1:],2)); p.PLAIN0=p.PLAIN
# row engine without the plain step
C=dict(CURVES['today'][0]); p.PLAIN0=8.5; print('today, but k=1 costs 8.5 ms (row engine): threshold .45',[round(1e3*r[0]/r[1]) for r in (play([x],thr(.45),C,dr) for x in T.values())]); p.PLAIN0=p.PLAIN
print('\n3. match statistics on the text the model wrote; own and long from the cards (draft/work/cards/loop2.log), no draft data for them')
g={n:(x.t,x.P) for n,x in T.items()}
for l in open(HERE+'draft/work/cards/loop2.log',errors='replace'):
    m=re.match(r'\s*case (own|long): (\d+) tokens in, out: ([\d ]+)',l)
    if m:
        o=[int(v) for v in m[3].split()]; f={'own':'synth/work/own140.i32','long':'ref/work/golden/long.i32'}[m[1]]
        pr=[int(v) for v in np.fromfile(HERE+f,dtype=np.int32)[:int(m[2])]]; g.setdefault(m[1],(pr+o,int(m[2])))
print('| text | prompt | written | n=1 | 2 | 3-4 | 5-7 | 8+ | right tokens in a row after n >= 5: mean, >=1, >=3, >=5, >=7 |')
for n,(t,P) in g.items():
    x=Text(); x.t=t; x.A=list(range(P-1,len(t)-8)); prep(x); b=[bucket(x.m[a]) for a in x.A]; s=[x.run[a] for a in x.A if x.m[a]>=5]
    print(f'| {n} | {P} | {len(t)-P} | '+' | '.join(f'{100*b.count(i)/len(b):.0f} %' for i in range(1,6))+' | '+(f'{len(s)} places: {np.mean(s):.1f}, '+', '.join(f'{np.mean([r>=q for r in s]):.2f}' for q in (1,3,5,7)) if s else 'none')+' |')
    if n in ('own','long'):
        for K in (4,6,8):
            C=CURVES['today'][0]; r=play([x],lambda x,a,K=K:('m',K-1) if x.m[a]>=5 else ('p',0),C,0); q=play([x],lambda x,a,K=K:('m',K-1) if x.m[a]>=5 else ('p',0),CURVES['plan 15.3'][0],0); print(f'   match n >= 5 or plain, {K} rows: today {1e3*r[0]/r[1]:.0f}, plan 15.3 {1e3*q[0]/q[1]:.0f} tok/s, {r[0]/r[2]:.2f} tokens a round')
print('\n4. rows on a match of n >= 5 (all four texts, short): a further row k pays while C(k) - C(k-1) < P(run >= k-1) x ms per token')
s=[x.run[a] for x in T.values() for a in x.A if x.m[a]>=5]; print(len(s),'places;', ' '.join(f'row {k}: {np.mean([r>=k-1 for r in s]):.2f} -> {4*np.mean([r>=k-1 for r in s]):.1f} ms at 250 tok/s;' for k in range(2,9)))
d=[(x.run[a],int(x.ok[a][:3].sum())) for x in T.values() for a in x.A if x.m[a]>=5]; print('there: match right (up to 3) mean',np.mean([min(a,3) for a,b in d]),'draft model',np.mean([b for a,b in d]))
print('\n5. today with k = 1 at 8.5 ms after a draft step (row engine as it is; the plain 7.64 uses work started ahead)')
C=CURVES['today'][0]; p.PLAIN0=8.5
for th in (.45,.6,.8,.9): v=[1e3*r[0]/r[1] for r in (play([x],thr(th),C,dr) for x in T.values())]; print(f'  threshold {th}:',[round(i) for i in v],round(4/sum(1/i for i in v),1))
