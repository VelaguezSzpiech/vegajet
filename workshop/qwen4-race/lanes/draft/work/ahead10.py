# DERIVED policy replay. Synthetic per-chat score distributions, not a reconstruction
# of the cards. Hold the true cost credit constant and sweep the planning credit.
import random
from roundsim import T,refresh
for n in (16,20,24):
 rng=random.Random(10730+n);target=30 if n==16 else 32
 samples=[]
 for r in range(1000):
    p=[]
    for i in range(n):
        if rng.random()<.014:p.extend(.93**j for j in range(1,8));continue
        q=rng.random();hot=.84 if n==16 else .79
        if q<hot:p.append(.935)
        elif q<.94:p.append(.67)
    tok=n;shapes=[]
    for j in range(len(p)+1):
        if j:tok+=p[j-1]
        else:p.sort(reverse=True)
        t=T[n,n+j]+refresh(n,tok,True)+(2.5 if n>=20 and j+n>32 else 0)
        shapes.append((n+j,tok,t))
    samples.append(shapes)
 for credit in (-1,0,.15,.3,.45,.6):
    before=tokens=hits=rows=0
    for s in samples:
        m,e,t=max(s,key=lambda x:x[1]/(x[2]-max(credit,0)*(x[0]==target)))
        hits+=m==target;rows+=m;tokens+=e;before+=t-.3*(credit>=0 and m==target)
    print('DERIVED',n,'target',target,'credit',credit,'hit %.3f rows %.2f t/s %.3f'%(hits/len(samples),rows/len(samples),1000*tokens/before/n))
