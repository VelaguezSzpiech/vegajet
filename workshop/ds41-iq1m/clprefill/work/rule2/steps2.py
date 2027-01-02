"""What drafting brings on prose with the whole stack (cards/scoresh_stack, score1m_stack): times by rows, what the unused drafts cost, bounds from what the passes know per position. Writes costs_<place>.txt for rule_stack.cpp."""
import re
from statistics import mean
from collections import defaultdict
D=2.05 # ms the host waits for one draft call (drafter counts of the logs, see below); the rest of wall-target stays with the step
P=defaultdict(list); T=''
for f in ('scoresh_stack','score1m_stack'):
    t=open(f'../cards/{f}.log',errors='replace').read(); T+=t
    for a,p,s,r,k,w,d in re.findall(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms.*? drafted=(\d)',t):
        q=P[p,a.startswith('dspark')]
        if s=='1': q.append([])
        q[-1].append((int(r),int(k),float(w),int(d)))
print('draft call, from the logs:',[x for x in re.findall(r'MEASURED SPEC draft cost .*',T)][:1])
for p in dict.fromkeys(k[0] for k in P):
    pl=[s for r in P[p,False] for s in r]; dr=P[p,True]; v=[s for r in dr for s in r]; W=sum(s[1] for s in v); plain=mean(s[2] for s in pl); now=sum(s[2] for s in v)/W
    cost={r:[s[2]-(D if s[3] else 0) for s in v if s[0]==r] for r in range(1,7)}; c={r:mean(x) if x else None for r,x in cost.items()}
    for r in range(1,7): # row counts this place never used: the line through the ones it has
        if c[r] is None: a=[q for q in c if c[q] and q>1]; c[r]=c[a[-1]]+(r-a[-1])*(c[a[-1]]-c[a[0]])/max(1,a[-1]-a[0])
    with open(f'costs_{p.replace("@","_")}.txt','w') as f:
        for r in range(1,7): x=cost[r] or [c[r]]; f.write(f'{r} {len(x)} '+' '.join('%.3f'%y for y in x)+'\n')
        f.write(f'0 {len(pl)} '+' '.join('%.3f'%s[2] for s in pl)+'\n')
    un=[s for s in v if s[0]==1 and s[3]]; print(f'\n== {p}: plain {plain:.2f} ms/word, drafted {now:.2f}, {len(v)} steps {W} words; time by rows without draft',{r:round(x,1) for r,x in c.items()})
    print(f'   drafts made {sum(s[3]>0 for s in v)}, not used {len(un)} ({len(un)/len(v):.0%} of steps): {D*len(un)/len(v):.2f} ms per step, {D*len(un)/W:.2f} ms per word -> {now-D*len(un)/W:.2f} if it were known before the draft')
    for r in range(2,7):
        x=[s for s in v if s[0]==r]
        if x: k=mean(s[1] for s in x); print(f'   {r} rows: {len(x):3} steps, {k:.2f} words, {c[r]+D:.2f} ms with the draft = {(c[r]+D)/k:.2f} ms/word; all rows right {sum(s[1]==r for s in x)/len(x):.0%}, none {sum(s[1]==1 for s in x)/len(x):.0%}; against as many plain words {(plain*k-c[r]-D):+.2f} ms a step')
    # known part of a perfect choice, step by step inside each pass (passes write different words, so nothing is carried from one to another):
    # a draft that was not used is not made; a step that kept k words is made with k rows (k=1: plain, no draft)
    A=sum(c[1]+(s[2]-D-c[1]) if s[0]==1 and s[3] else s[2] for s in v)/W; B=sum((s[2]-D if s[0]==1 and s[3] else s[2]) if s[1]==s[0] else (c[s[1]]+(D if s[1]>1 else 0)) for s in v)/W
    print(f'   perfect, known part: unused drafts never made {A:.2f}; and no wrong row checked {B:.2f} ms/word = {(now-B)*W/len(v):.2f} ms per step')
