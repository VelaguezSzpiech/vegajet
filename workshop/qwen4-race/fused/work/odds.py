"""odds.py: replays logged drafts (margin, held) under different stopping rules. Forecasts, not measurements."""
import glob,re,sys
D=.58; C=[0,4.9,6.2,7.05,8.0,9.8,10.4,11.0,11.6]   # ms per draft; ms per check by rows (build57)
E=[.5,1,1.5,2,3,4,6,10]
b=lambda m:sum(m>=e for e in E)
texts=[]
for f in sorted(glob.glob('look/drafts-*.log')):
    for l in open(f,errors='ignore'):
        if l.startswith('draft log:'):
            s=[]
            for x in l[10:].split():
                d,m,o=x.split(':'); d=int(d)
                if d==0: s.append([])
                s[-1].append((float(m),int(o)))
            texts.append((f.split('-')[-1][:-4],s))
import random
def play(rounds,rule,cost=C):
    """The log knows each round up to its first wrong draft. Later drafts are still made and paid for: their margins are drawn from
    drafts of the same text. A round that held completely runs on into the next one (its free token counts as a held draft)."""
    rnd=random.Random(1); pool=[m for r in rounds for m,_ in r]; good=[m for r in rounds for m,o in r if o]
    runs=[[]]
    for r in rounds:
        runs[-1]+=r
        if r and r[-1][1]: runs[-1].append((rnd.choice(good),1))
        else: runs.append([])
    if runs[-1]: runs[-1][-1]=(runs[-1][-1][0],0)
    tok=ms=0; used=[0]*8
    for r in runs:
        i=0
        while i<len(r):
            k=made=0; reach=1
            while made<7:
                m,o=r[i+made] if i+made<len(r) else (rnd.choice(pool),0)
                made+=1; ok=rule.keep(made,reach,m); more=ok and rule.more(made,reach,m); reach*=rule.p(made-1,m)
                if ok: k=made
                if not more: break
            a=0
            while a<k and i+a<len(r) and r[i+a][1]: a+=1
            tok+=a+1; ms+=D*made+cost[k+1]+EXTRA; used[k]+=1; i+=a+1
    return tok,ms,used
EXTRA=.45  # refresh rows in the first draft, reading, host
class Fixed:
    def __init__(s,n): s.n=n
    def p(s,d,m): return 1
    def keep(s,k,r,m): return True
    def more(s,k,r,m): return k<s.n
def table(rounds,depth=False):
    h=[[.5,1] for _ in range(9)]; n=[[.7,1] for _ in range(9)]
    for r in rounds:
        for j,(m,o) in enumerate(r):
            h[b(m)][0]+=o; h[b(m)][1]+=1
            if o and j+1<len(r): n[b(m)][0]+=r[j+1][1]; n[b(m)][1]+=1
    return [x/y for x,y in h],[x/y for x,y in n]
class Rule:
    def __init__(s,t,rate): s.h,s.n=t; s.rate=rate
    def p(s,d,m): return s.h[b(m)]
    def keep(s,k,r,m): return r*s.h[b(m)]>s.rate*(C[k+1]-C[k])
    def more(s,k,r,m): return r*s.n[b(m)]>s.rate*(C[k+2]-C[k+1]+D) if k<7 else False
if __name__=='__main__':
    allr=[r for _,s in texts for r in s]; t=table(allr)
    print('texts',len(texts),'rounds',len(allr),'judged',sum(map(len,allr)))
    print('holds by margin    ',' '.join('%.3f'%x for x in t[0])); print('next holds by margin',' '.join('%.3f'%x for x in t[1]))
    for i in range(7):
        q=[r[i][1] for r in allr if len(r)>i]; print('depth',i,'%.3f of %d'%(sum(q)/max(1,len(q)),len(q)),end='; ')
    print()
    for i,(name,s) in enumerate(texts):
        o=table([r for j,(_,q) in enumerate(texts) if j!=i for r in q])   # the text itself is left out
        row=[]
        for ru in [Fixed(n) for n in range(1,8)]+[Rule(o,x) for x in (.2,.25,.3,.35,.4)]:
            tok,ms,u=play(s,ru); row.append(tok*1e3/ms)
        print('%-6s'%name,'fixed 1-7:',' '.join('%4.0f'%x for x in row[:7]),'| rule:',' '.join('%4.0f'%x for x in row[7:]),'| drafts used by rule .3:',play(s,Rule(o,.3))[2])
