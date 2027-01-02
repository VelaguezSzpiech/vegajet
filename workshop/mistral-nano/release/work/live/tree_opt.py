#!/usr/bin/env python3
"""tree_opt.py: the best guess tree for each position when only the head's own probabilities are known, with a 95% range.
Dinkelbach: maximise tokens - lam*ms per position (expected tokens from the head's probabilities), lam found so that the total is zero.
Tokens are then counted from what the model really wrote. Range: bootstrap over blocks of 10 neighbouring positions.
Same limits as tree_limit.py: positions judged one by one, 3 prompts, no physical ceiling."""
import json, heapq, collections, random
T=[json.loads(l.split(' ',1)[1]) for l in open('/srv/dev-bulk/builds/m5n/neonmtp/work/probe_real.log',errors='replace') if l.startswith('VJ_M5N_TREE ')]
T=[t for t in T if 'rust' not in t['id'] and 'code' not in t['id'] and t.get('shift',0)==0]
RAW=4.70; C=[4.70,5.71,6.55,7.26]+[7.26+.71*i for i in range(1,5)]   # 5-8 rows: cheaper than measured
def grow(t):  # (rows, levels, expected tokens, real tokens) for every tree size
    ch=collections.defaultdict(list)
    for cid,par,dep,_,p,rk,ok in t['edges']: ch[par].append((cid,dep,p*1e-5,rk,ok))
    q=[(-p,rk,c,d,ok) for c,d,p,rk,ok in ch[0]]; heapq.heapify(q); o=[(1,0,1.,1)]; e=1.; lev=best=0
    while len(o)<8 and q:
        p,rk,c,d,ok=heapq.heappop(q); e-=p; lev=max(lev,d); best=max(best,d if ok else 0); o.append((len(o)+1,lev,e,1+best))
        for c2,d2,p2,rk2,ok2 in ch[c]: heapq.heappush(q,(p*p2,rk2,c2,d2,ok2))
    return o
G=[grow(t) for t in T]
def solve(cost,dr):
    lam=1/RAW
    for _ in range(40):
        pick=[max(g,key=lambda x:x[2]-lam*(cost[x[0]-1]+dr*x[1])) for g in G]
        ms=[cost[x[0]-1]+dr*x[1] for x in pick]; lam=sum(x[2] for x in pick)/sum(ms)
    return pick,ms,lam
random.seed(1); B=[range(i,min(i+10,len(T))) for i in range(0,len(T),10)]
def rep(name,cost,dr):
    k,ms,lam=solve(cost,dr); r=RAW*sum(x[3] for x in k)/sum(ms); bs=[]
    for _ in range(4000):
        ii=[i for b in random.choices(B,k=len(B)) for i in b]; bs.append(RAW*sum(k[i][3] for i in ii)/sum(ms[i] for i in ii))
    bs.sort(); print('%-44s x%.2f, 95%% range %.2f-%.2f (head expects x%.2f), %.1f rows'%(name,r,bs[100],bs[3899],lam*RAW,sum(x[0] for x in k)/len(k)))
rep('measured times',C,.34); rep('drafts free',C,0.)
for f in (.75,.5,.35,.25,.15,0.):
    rep('extra rows and drafts at %d%% of their cost'%(f*100),[RAW+f*(c-RAW) for c in C],.34*f)
