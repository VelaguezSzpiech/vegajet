# picks which codes are paired by trits 0..3 (S=1) and which by 4..7, so that every group has an even number (linear equations mod 2)
import random
from grid import G
random.seed(5); n=2048
A=[sum((g[k]+1)*3**k for k in range(4)) for g in G]; B=[sum((g[k+4]+1)*3**k for k in range(4)) for g in G]
R=[[sum(1<<i for i in range(n) if A[i]==a),0] for a in range(81)]
for b in range(81):
    m=sum(1<<i for i in range(n) if B[i]==b); R.append([m,bin(m).count('1')&1])
used=set(); piv=[]; perm=list(range(n)); random.shuffle(perm)
for c in perm:
    p=next((k for k in range(162) if k not in used and R[k][0]>>c&1),None)
    if p is None: continue
    used.add(p); piv.append((c,p))
    for k in range(162):
        if k!=p and R[k][0]>>c&1: R[k][0]^=R[p][0]; R[k][1]^=R[p][1]
assert all(r[0] or not r[1] for r in R),'no solution'
fm=((1<<n)-1)
for c,_ in piv: fm&=~(1<<c)
for t in range(5000):
    s=random.getrandbits(n)&fm; x=s
    for c,p in piv:
        if (bin(R[p][0]&s).count('1')&1)^R[p][1]: x|=1<<c
    if bin(x).count('1')%128==0: break
else: raise SystemExit('none')
print('codes paired by the low half',bin(x).count('1'))
open('sel.txt','w').write('\n'.join(f"{x>>i&1} {A[i]} {B[i]}" for i in range(n)))
