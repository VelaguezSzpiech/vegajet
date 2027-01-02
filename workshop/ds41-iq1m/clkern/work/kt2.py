#!/usr/bin/env python3
"""kt2.py TRACE(clstep format) ROWS: us per step and launches per kernel and card, idle time per card, median over steps."""
import sys,collections,statistics as st
P=collections.defaultdict(list); rows={}; cur=None
for l in open(sys.argv[1]):
    p=l.rstrip('\n').split('\t')
    if p[0]=='M' and p[3]=='begin':
        cur=(p[1],int(p[2])); rows[cur]=cur[1]
    if p[0]!='P' or p[4]=='BARRIER': continue  # barriers have no device timestamp
    if not 0 < int(p[10]) <= int(p[11]): raise ValueError(f'bad timestamp: {p[:5]}')
    if cur is None or cur[0]!=p[1]: raise ValueError('packet outside marked step')
    P[cur].append(p)
want=int(sys.argv[2]); T=collections.defaultdict(lambda:[[],[],[]]); N=collections.defaultdict(lambda:[0,0,0]); idle=[[],[],[]]; span=[[],[],[]]
S=[s for s in P if rows.get(s)==want]
for s in S:
    acc=collections.defaultdict(lambda:[0,0,0]); cnt=collections.defaultdict(lambda:[0,0,0])
    for r in range(3):
        q=sorted((int(p[10]),int(p[11]),p[4].replace('vj_ds41_iq1m_',''),p[5]) for p in P[s] if int(p[2])==r)
        if not q: raise ValueError(f'missing rank {r} in {s}')
        proj=0
        e=q[0][0]; busy=0
        for a,b,k,g in q:
            if want==1 and k=='dense_q5k_row1_f32':
                k+=':'+('qb','oa','ob','shared_down')[proj%4]; proj+=1
            busy+=max(0,b-max(a,e)); e=max(e,b); acc[k][r]+=(b-a)*.04; cnt[k][r]+=1
        if proj and proj!=160: raise ValueError(f'unexpected M1 sequence length: {proj}')
        span[r].append((e-q[0][0])*.04); idle[r].append((e-q[0][0]-busy)*.04)
    for k in acc:
        for r in range(3): T[k][r].append(acc[k][r]); N[k][r]=cnt[k][r]
print('steps',len(S),'span',[round(st.median(x)) for x in span],'idle',[round(st.median(x)) for x in idle])
for k,v in sorted(T.items(),key=lambda kv:-max(st.median(x) if x else 0 for x in kv[1])):
    print(f'{k[:34]:34s}'+' | '.join(f'{N[k][r]:4d}x = {st.median(v[r]):7.0f}' for r in range(3)))
