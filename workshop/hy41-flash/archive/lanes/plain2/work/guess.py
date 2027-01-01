#!/usr/bin/env python3
"""How often could the 16 experts of a layer be known before its input is? Guess = the K best by a score from the past only: the previous token's
experts, how often each was used so far (decaying), and the experts this token id used last time. Reference routes, second half of the text counted."""
import sys,collections as C
for f in sys.argv[1:]:
    rows=C.defaultdict(list)
    for i,x in enumerate(open(f)):
        if i: v=list(map(int,x.split())); rows[v[0]].append((v[2],v[3:]))
    hit=C.Counter(); n=0
    for l,v in rows.items():
        s=[0.]*512; last={}; prev=[]
        for i,(t,e) in enumerate(v):
            if i>=len(v)//2:
                q=s[:]
                for x in prev: q[x]+=1.
                for x in last.get(t,()): q[x]+=6.
                o=sorted(range(512),key=lambda x:-q[x]); E=set(e); n+=16
                for K in (16,32,64): hit[K]+=len(E&set(o[:K]))
                hit['prev']+=len(E&set(prev))
            s=[x*.97 for x in s]
            for x in e: s[x]+=.3
            prev=e; last[t]=e
    print(f.split('/')[-1],len(v),'positions',' '.join(f'{k}: {100*h/n:.0f}%' for k,h in hit.items()))
