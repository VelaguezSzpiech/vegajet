"""Copying from the context: next word taken from the last place where the same n words stood before. Real following words are the truth. Counts only places the draft could use; share = of all places."""
import numpy as np
L='/srv/dev/projects/ds41-iq1m/'; P={}
for n,f in (('p12k_on (prose, 12K)','clrace3/work/long/p12k_on.ids'),('m12k_on','clrace3/work/long/m12k_on.ids'),('n64k','clctx/work/long/n64k.ids'),('n262k','clctx/work/long/n262k.ids')): P[n]=np.fromfile(L+f,'i4')
for l in open('../score_short.txt'): w=l.split(); P[w[0]]=np.array(list(map(int,w[2:])))
for name,x in P.items():
    if name.startswith('p-') and len(x)==1200+1: x=x[1:]
    out=[]
    for n in (2,3,4,6,8):
        last={}; use=hit=run=0; X=x.tolist(); start=max(n,len(X)//2)
        for i in range(n,len(X)-5):
            g=tuple(X[i-n:i]); j=last.get(g)
            if i>=start and j is not None:
                use+=1; k=0
                while k<5 and X[j+k]==X[i+k]: k+=1
                hit+=k>0; run+=k
            last[g]=i
        N=len(X)-5-start; out.append(f'{n}: {use/N:.3f}, {hit/max(1,use):.2f}, {run/max(1,use):.1f}')
    print(f'{name:22} {len(x):7} words, distinct {len(set(x.tolist()))/len(x):.2f} | match length: share of places, first word right, words right |',' | '.join(out))
