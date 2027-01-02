#!/usr/bin/env python3
"""tree_limit.py: what guess TREES (several candidates per position) could reach with this draft head. Real-weight candidates and
probabilities of 210 prose positions (neonmtp/work/probe_real.log, VJ_M5N_TREE), step times measured in the final runs.
A tree is grown by cumulative probability (the best order when only the head's own probabilities are known) and stopped by a threshold.
Estimates for the tested policies, not a universal ceiling: positions are judged one by one (not decoded in sequence), drafts looked at and dropped are not charged."""
import json, heapq, collections
T=[json.loads(l.split(' ',1)[1]) for l in open('/srv/dev-bulk/builds/m5n/neonmtp/work/probe_real.log',errors='replace') if l.startswith('VJ_M5N_TREE ')]
T=[t for t in T if 'rust' not in t['id'] and 'code' not in t['id'] and t.get('shift',0)==0]
R4=[4.70,5.71,6.55,7.26]                                  # one chat, measured (limit.txt)
MEAS=R4+[9.26,9.76,10.45,11.07]                           # 5-8 rows: 4 chats (l4/mtp.log); these include drafting, so DR counts twice there
OPT=R4+[7.26+.71*i for i in range(1,5)]                   # 5-8 rows if each cost only what the 4th row costs
DR=0.34
def run(M,tau,cost,dr):
    tok=ms=0; rows=0
    for t in T:
        ch=collections.defaultdict(list)
        for cid,par,dep,_,p,rk,ok in t['edges']: ch[par].append((cid,dep,p*1e-5,rk,ok))
        q=[(-p,rk,c,d,ok) for c,d,p,rk,ok in ch[0]]; heapq.heapify(q); m=1; best=0; lev=0
        while m<M and q and -q[0][0]>=tau:
            p,rk,c,d,ok=heapq.heappop(q); m+=1; lev=max(lev,d)
            if ok: best=max(best,d)
            for c2,d2,p2,rk2,ok2 in ch[c]: heapq.heappush(q,(p*p2,rk2,c2,d2,ok2))
        tok+=1+best; ms+=cost[m-1]+dr*lev; rows+=m
    return R4[0]*tok/ms, tok/len(T), rows/len(T)
print(len(T),'prose positions of',sorted({t['id'] for t in T}))
for name,cost,dr in [('measured step and draft times',MEAS,DR),('measured steps, drafts free',MEAS,0.),('5-8 rows cheaper than measured',OPT,DR),('the same, and drafts free',OPT,0.)]:
    b=max((run(M,tau/50,cost,dr),M,tau/50) for M in range(2,9) for tau in range(0,40))
    print('%-34s best x%.2f (%.2f tokens and %.1f rows per step; up to %d rows, threshold %.2f)'%(name,*b[0],b[1],b[2]))
b=run(4,0,R4+[9]*4,DR); print('4 rows always: x%.2f, %.2f tokens per step'%b[:2])
print('one chain of 3, every extra row and draft free (14 prompts, limit.txt): %.2f tokens per step'%(1+.294+2*.177+3*.115))
