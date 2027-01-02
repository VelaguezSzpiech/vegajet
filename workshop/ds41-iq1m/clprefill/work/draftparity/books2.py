"""1) Which repeats make Buddenbrooks stand out. 2) How often is the draft wrong where a copy is right: recorded answers (16 texts, prompt + answer as context, draft = CPU reference), 3) what follows for novels."""
import numpy as np; from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); X=np.fromfile('book_Buddenbrooks.ids','i4').tolist(); s=max(len(X)*3//4,len(X)-20005)
last={}; i=6; runs=[]; skip=0
for i in range(6,len(X)-5):
    g=tuple(X[i-6:i]); j=last.get(g)
    if i>=s and j is not None and i>=skip:
        k=0
        while i+k<len(X) and X[j+k]==X[i+k]: k+=1
        if k>=20: runs.append((k,i,T.decode(X[i:i+18]))); skip=i+k
    last[g]=i
print('Buddenbrooks last part from',s,'repeated runs of 20 or more words:',len(runs),'with',sum(r[0] for r in runs),'words'); [print('  ',r) for r in sorted(runs,reverse=True)[:6]]
z=np.load('/srv/dev/projects/ds41-iq1m/clprose/work/cache/all16.npz'); names=sorted({k.split('/')[0] for k in z.files})
for grp in ('prose','code'):
    for n in (2,3,4,5):
        c=np.zeros(6); N=0; gain=[]; repl=[]
        for t in names:
            if not t.startswith(grp): continue
            ids=z[t+'/ids'].tolist(); a=z[t+'/a']; L=z[t+'/lin_id'][:,:,0]
            for k,q in enumerate(a.tolist()):
                e=q+1; w=ids[e:e+5]  # words up to q are known
                if len(w)<5: continue
                N+=1; d=int(np.cumprod(L[k]==np.array(w)).sum()); g=ids[e-n:e]; j=next((j for j in range(e-1,n-1,-1) if ids[j-n:j]==g),None); m=0
                if j is not None:
                    while m<5 and ids[j+m]==w[m]: m+=1
                    c[0]+=1; c[1]+=m>0; c[2]+=m>0 and d==0; repl.append(m-d)
                c[3]+=d==0; c[4]+=d==0 and j is not None; gain.append(max(m,d)-d)
        print(f'{grp} {n} equal words: {N} places, draft word 1 wrong {c[3]/N:.2f}; copy exists at {c[0]/N:.2f}, right {c[1]:.0f}, of these draft wrong {c[2]:.0f} ({c[2]/max(1,c[1]):.2f}); of {c[4]:.0f} places with copy and draft wrong the copy is right at {c[2]/max(1,c[4]):.3f}; words per step: best of both {np.mean(gain):+.3f} (cannot be known beforehand), copy instead of draft {np.sum(repl)/N:+.3f}')
