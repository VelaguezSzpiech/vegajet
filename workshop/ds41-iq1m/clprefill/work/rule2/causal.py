"""Skip the draft by what is known BEFORE the step (rows, kept, drafted of the steps before). Words, offers and hits from recorded steps, times of the whole stack (costs_*.txt). Gain of a draft step = time of as many plain words - its time."""
import re
from statistics import mean
from collections import defaultdict
D=2.05; C={}
for p in ('p-trial','p-anne','p-immensee','p1m_1047744','p1m_1047936'):
    C[p]={int(l.split()[0]):mean(map(float,l.split()[2:])) for l in open(f'costs_{p}.txt')}
R=defaultdict(list) # text -> passes
for f in ('scoresh_stack','score1m_stack','scoresh_on','score1m_on','prose1','prose2','comb1m_a','comb1m_b','comb12_a','comb12_b'):
    t=open(f'../cards/{f}.log',errors='replace').read()
    if 'SAMETEXT every arm' in t: tag='same'
    else: tag='free'
    for a,p,s,r,k,d in re.findall(r'SPEC STEP (dspark\S*) (\S+) s=(\d+) rows=(\d) keep=(\d).*? drafted=(\d)',t):
        key=(f,a[17:],p)
        if s=='1': R[key].append([])
        R[key][-1].append((int(r),int(k),int(d)))
print(len(R),'groups of passes,',sum(len(r) for v in R.values() for r in v),'steps')
def cost(key): p=key[2].replace('@','_'); return C[p] if p in C else {r:(C['p-anne'][r]+C['p1m_1047744'][r])/2 for r in range(7)}
def text(key): return key[2]
def gain(c,s): return s[1]*c[1]-(c[s[0]]+D)     # against plain steps inside a draft run
# value of making the draft, by the state before
def state(run,i):
    a=run[i-1]; b=run[i-2]
    x=lambda s:'skip' if not s[2] else 'unused' if s[0]==1 else 'none right' if s[1]==1 else 'some' if s[1]<s[0] else 'all'
    return x(b)+' > '+x(a)
S=defaultdict(lambda: defaultdict(list))
for k,runs in R.items():
    c=cost(k)
    for run in runs:
        for i in range(2,len(run)):
            if run[i][2]: S[state(run,i)][text(k)].append(gain(c,run[i]))
print('gain of the next draft in ms against plain words, by the two steps before (all, then lowest and highest text with 10 or more)')
for st,v in sorted(S.items(),key=lambda x:mean(sum(x[1].values(),[]))):
    al=sum(v.values(),[]); m=[mean(x) for x in v.values() if len(x)>=10]
    if len(al)>=15: print(f'  {st:26} n={len(al):4} {mean(al):+6.2f}   '+(f'{min(m):+.2f} .. {max(m):+.2f}' if m else ''))
# rule: after n unused or useless drafts in a row leave m drafts out. A left-out draft writes one word; the pass is not re-simulated beyond it (the words behind it would be drafted from another place)
def rule(run,c,n,m):
    t=w=0; bad=0; left=0
    for s in run:
        if left and s[2]: t+=c[1]*s[1]; w+=s[1]; left-=s[1]; left=max(left,0); continue # the same words written one by one: an upper time
        t+=c[s[0]]+(D if s[2] else 0); w+=s[1]
        if s[2]: bad=bad+1 if s[1]==1 else 0
        if bad>=n: left=m; bad=0
    return t,w
places=sorted({text(k) for k in R})
def total(n,m,only): 
    t=w=0
    for k,runs in R.items():
        if text(k) in only:
            for r in runs: a,b=rule(r,cost(k),n,m); t+=a; w+=b
    return t/w
grid=[(n,m) for n in (1,2,3,4,5,6,8) for m in (1,2,3,4,6,8,12,16,24)]
print('\npause rule, ms per word: text | today | best setting chosen on the OTHER texts, its result here | best chosen on this text')
for p in places:
    o=[x for x in places if x!=p]; g=min(grid,key=lambda q:total(*q,o)); h=min(grid,key=lambda q:total(*q,[p])); now=total(99,0,[p]); st=[len(r) for k,v in R.items() if text(k)==p for r in v]; w=sum(s[1] for k,v in R.items() if text(k)==p for r in v for s in r)/sum(st)
    pl=cost(('','',p))[1]
    print(f'  {p:16} {now:6.2f} | {g} {total(*g,[p]):6.2f} ({(now-total(*g,[p]))*w:+.2f} ms per step) | {h} {total(*h,[p]):6.2f} ({(now-total(*h,[p]))*w:+.2f}) | plain steps only {pl:.2f}')
# On/off by the running account: when the last N steps together cost more than the same words written plainly (by thr ms a word), write m words plainly, then try again
def account(run,c,N,thr,m):
    t=w=0; win=[]; left=0
    for s in run:
        if left>0: t+=c[1]*s[1]; w+=s[1]; left-=s[1]; continue
        x=c[s[0]]+(D if s[2] else 0); t+=x; w+=s[1]; win.append((x,s[1])); win=win[-N:]
        if len(win)==N and sum(a for a,_ in win)>sum(b for _,b in win)*(c[1]+thr): left=m; win=[]
    return t,w
def tot2(q,only):
    t=w=0
    for k,runs in R.items():
        if text(k) in only:
            for r in runs: a,b=account(r,cost(k),*q); t+=a; w+=b
    return t/w
grid=[(N,thr,m) for N in (4,6,8,12,16,24,32) for thr in (0,.5,1,2) for m in (4,8,16,32,64,200)]
print('\naccount rule (steps looked at, ms per word over plain, words written plainly):')
for p in places:
    o=[x for x in places if x!=p]; g=min(grid,key=lambda q:tot2(q,o)); h=min(grid,key=lambda q:tot2(q,[p])); now=tot2((10**6,0,0),[p]); st=sum(len(r) for k,v in R.items() if text(k)==p for r in v); w=sum(s[1] for k,v in R.items() if text(k)==p for r in v for s in r)/st
    print(f'  {p:16} {now:6.2f} | {g} {tot2(g,[p]):6.2f} ({(now-tot2(g,[p]))*w:+.2f} ms per step) | best here {h} {tot2(h,[p]):6.2f} ({(now-tot2(h,[p]))*w:+.2f}) | never drafting {(now-cost(("","",p))[1])*w:+.2f} ms per step')
