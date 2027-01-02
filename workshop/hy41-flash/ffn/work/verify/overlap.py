#!/usr/bin/env python3
"""How many of the 16 experts neighbouring rows share, from the recorded routes (MEASURED, exact CPU reference). Distinct experts of k rows, and by how many rows each is used."""
import numpy as np, collections
G='/srv/dev-bulk/builds/hy41/ref/golden/exact/'
# formats: layers of down and gate/up
def rows(n):
    a=np.array([x for x in (s.split() for s in open(G+n+'.experts.tsv').readlines()[1:]) if len(x)==19],int); r={}
    for l in range(1,42):
        m=a[a[:,0]==l]; m=m[np.argsort(m[:,1],kind='stable')]; _,i=np.unique(m[:,1],return_index=True); m=m[i]; r[l]=(m[:,1],m[:,3:])
    return r
print('| text, positions | rows | distinct (of 16 k) | against one row | used by 1/2/3/4 rows | shared by neighbours | 90 % of launches at most | layers low to high |\n|---|---|---|---|---|---|---|---|')
for n,lo,hi in (('draft_en',30,330),('draft_code',30,330),('tool',50,232),('long',1100,1250)):
    S=rows(n)
    for k in (2,3,4):
        per=[]; c=collections.Counter(); z=0; allu=[]; pair=[]
        for l,(p,ids) in S.items():
            s=[i for i in range(len(p)-k+1) if lo<=p[i]<hi and p[i+k-1]==p[i]+k-1]; u=[]
            for i in s:
                v,m=np.unique(ids[i:i+k],return_counts=True); u.append(len(v)); c.update(m.tolist()); z+=1
                pair.append(len(np.intersect1d(ids[i],ids[i+1])))
            per.append(np.mean(u)); allu+=u
        print(f"| {n} {lo}-{hi} | {k} | {np.mean(allu):.1f} | {np.mean(allu)/16:.2f} | {'/'.join(f'{c[j]/z:.1f}' for j in range(1,k+1))} | {np.mean(pair):.1f} of 16 | {np.quantile(allu,.9):.0f} | {min(per):.0f} to {max(per):.0f} |")
