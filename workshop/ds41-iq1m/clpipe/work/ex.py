"""Exchange launches: bytes, time and rate per kind, card and position: python3 ex.py FILE.tsv"""
import sys,statistics as st
from collections import defaultdict
from tl import load
L=load(sys.argv[1]);D=defaultdict(list)
for s,q in L.items():
    for r in range(3):
        ph=[p for p in q['m']];v=q['p'][r]
        def phase(t):
            n='pre'
            for a,b in ph:
                if t>=b:n=a
            return n
        cnt=defaultdict(int)
        for n,x,y,a,b,raw in v:
            if n=='copy' and x*16>100000: by=x*16
            elif n=='reduce_dir': by=y*20480
            else: continue
            g=by/1e3/max(b-a,.1)
            if g>60: continue
            p=phase(a+1);cnt[n,p]+=1
            D[p,n,cnt[n,p] if n=='copy' else (cnt[n,p]-1)%3+1,r].append((by,b-a,a))
tot=[0]*3
print('phase kind position card | launches, MB per launch, median us, GB/s median, sum ms')
for k,v in sorted(D.items()):
    if sum(x[1] for x in v)<1500: continue
    print('%-10s %-10s %d card%d | %4d %7.2f %8.0f %6.2f %7.1f'%(*k,len(v),st.median(x[0] for x in v)/1e6,st.median(x[1] for x in v),st.median(x[0]/1e3/x[1] for x in v),sum(x[1] for x in v)/1e3))
    tot[k[3]]+=sum(x[1] for x in v)/1e3
print('sum ms per card',tot)
