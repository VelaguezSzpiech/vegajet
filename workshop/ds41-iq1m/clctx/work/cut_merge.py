#!/usr/bin/env python3
"""Layer 20 split: every card selects from its own third (top 512 rows; top 2,048 blocks of 8 with the last block of the third pinned, as
radix_*_m6 does), card 0 merges ids and scores. Is the result the selection over all rows? Rules of the kernels: score high to low, equal
scores by lower row, the newest block always in, output rising. Scores with many ties and zeros (the scorer cuts negative products to 0)."""
import numpy as np, sys
def cuts(n): m=n//768*256; return [(0,m),(m,m),(2*m,n-2*m)]
def top(key,k): k=min(k,len(key)); return np.sort(np.lexsort((np.arange(len(key)),-key))[:k])
def blocks(s):
    n=len(s); p=np.full((n+7)//8*8,-np.inf,np.float32); p[:n]=s; return p.reshape(-1,8).max(1)
def pinned(b): b=b.copy(); b[-1]=np.inf; return b
rng=np.random.default_rng(1); bad=cases=0
sizes=[131072,131079,174720,262144,262128,349440,524288,524289,1047920,1048000,1048576]
for n in sizes:
    for kind in range(7):
        s=rng.normal(0,1,n).astype(np.float32)
        if kind==1: s=np.maximum(s,0)                      # half of all scores are 0
        if kind==2: s=np.round(s*4)/4                      # few values, thousands of ties
        if kind==3: s=np.where(rng.random(n)<3e-4,s,0)     # fewer than 512 above 0: ties at 0 decide
        if kind==4: s=np.zeros(n,np.float32)
        if kind==5: s=np.sort(s)                           # the best all on the last card
        if kind==6: s=np.sort(s)[::-1].copy()              # the best all on card 0
        s=s.astype(np.float32); want=top(s,512); b=blocks(s); wantb=top(pinned(b),2048)
        ids=[];val=[];bi=[];bv=[]
        for a,m in cuts(n):
            c=s[a:a+m]; p=top(c,512); ids.append(a+p); val.append(c[p])
            lb=blocks(c); q=top(pinned(lb),2048); bi.append(a//8+q); bv.append(lb[q])   # true score of the pinned one travels along
            assert a%8==0
        ids=np.concatenate(ids); val=np.concatenate(val); bi=np.concatenate(bi); bv=pinned(np.concatenate(bv))
        ok=np.array_equal(ids[top(val,512)],want) and np.array_equal(bi[top(bv,2048)],wantb) and bi[-1]==(n-1)//8
        cases+=1; bad+=not ok
        if not ok: print('differs',n,kind)
print(f'{cases} cases, {bad} differ'); print('PASS' if not bad else 'FAIL'); sys.exit(bool(bad))
