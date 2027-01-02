import os; os.chdir('/srv/dev/projects/ds41-iq1m/clrace3/work')
from ceil import *
import collections
# further texts: prompts used for tuning by accept (not the held-out file)
X={n:[int(x) for x in t['ids']] for n,t in T.items()}
for l in open('../../accept/work/prompts_c2_staging.txt'):
    f=l.split(); X.setdefault('p_'+f[0],[int(x) for x in f[2:]])
for grp in ('prose','code','p_prose_p'):
    H=collections.defaultdict(lambda:[0,0])
    for n,t in X.items():
        if not n.startswith(grp): continue
        last={}; src=L=0
        for i,x in enumerate(t):
            if L:
                b=min(L,12); H[b][1]+=1; H[b][0]+=t[src]==x
            if L and t[src]==x: src+=1; L+=1
            else: L=0
            if i<2: continue
            k=tuple(t[i-2:i+1])
            if not L and k in last:
                src=last[k]; L=3
                while L<32 and src>L and t[src-L-1]==t[i-L]: L+=1
            last[k]=i+1
    print(grp,' '.join('%d:%d/%d'%(b,*H[b]) for b in sorted(H)))
