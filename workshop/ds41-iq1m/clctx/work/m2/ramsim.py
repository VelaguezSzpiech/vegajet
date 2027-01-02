"""ramsim.py : early expert fetch on the RECORDED routes of the prose text p12k, with the recorded steps (rows, kept) of prose_p12k arm dspark-lazy-prune. SIMULATED.
Queue, slots and times as in clrace3/work/early_sim3.py (218 us per expert, 236 slots). The router's guesses were not recorded for p12k, so they are drawn: per layer the hit rate of cold
experts and the number of wrong cold guesses per row of the 12 recorded texts, wrong ones by how often that layer guesses them. Check: same drawing on the 12 texts against their real guesses.
Rejected rows have no recorded routes: the words that really follow stand in."""
import re,collections,random,sys,numpy as np
P='/srv/dev/projects/ds41-iq1m/clprose/work/coldmem/'; src=open(P+'earlynorm.py').read(); exec(src[:src.index('hit=lambda')])
W='/srv/dev/projects/ds41-iq1m/clrace3/work/cards/'; T1=218.; AT={1:(120,160),2:(190,290),3:(220,330),4:(257,380),5:(293,430),6:(330,480)}
hitn=np.zeros((40,2)); wrong=[collections.Counter() for _ in range(40)]; nw=np.zeros(40)
for L in range(1,40):
    for i in range(n):
        g=[e for e in G['BN',1,L][i][:6].tolist() if not hot[L,e]]; r=[e for e in real[i][L] if not hot[L,e]]
        hitn[L]+=[sum(e in g for e in r),len(r)]
        for e in g:
            if e not in r: wrong[L][e]+=1; nw[L]+=1
print('cold experts among the first six guesses %.3f, wrong cold guesses per row and layer %.3f'%(hitn[:,0].sum()/hitn[:,1].sum(),nw.sum()/39/n))
def draw(rt,rng):          # guesses of one word, 40 layers
    o=[[]]
    for L in range(1,40):
        g=[e for e in rt[L] if not hot[L,e] and rng.random()<hitn[L,0]/max(1,hitn[L,1])]
        for _ in range(np.random.poisson(nw[L]/n)):
            if wrong[L]: g.append(rng.choices(list(wrong[L]),list(wrong[L].values()))[0])
        rng.shuffle(g); o.append(g)
    return o
def sim(rt,gs,steps,cnt,slots=236,early=True,delay=80.,cap=6,perfect=False):
    """steps=[(first word,rows)], counted from step cnt"""
    c=collections.OrderedDict(); out=[]
    for s,(p,m) in enumerate(steps):
        at,ff=AT[m]; now=q0=prev=wait=0.; need=0; sl=range(p,min(p+m,len(rt)))
        for L in range(40):
            want=list(dict.fromkeys(e for r in sl for e in rt[r][L] if not hot[L,e])); router=now+at; arr={}
            if early and L:
                b=max(q0,prev+delay); z=[gs[r][L] for r in sl] if not perfect else [want]
                first=list(dict.fromkeys(e for i in range(max(map(len,z),default=0)) for x in z for e in x[i:i+1]))
                for e in [e for e in first if (L,e) not in c][:cap]:
                    if b>=router and e not in want: c.popitem(False) if len(c)>=slots else 0; continue
                    if len(c)>=slots: c.popitem(False)
                    c[L,e]=1; b+=T1; arr[e]=b
                q0=b
            end=router
            for e in want:
                if (L,e) in c:
                    if e in arr: end=max(end,arr[e]); need+=1
                    c.move_to_end((L,e))
            for e in want:
                if (L,e) not in c:
                    q0=max(q0,router)+T1; end=max(end,q0); need+=1; c[L,e]=1
                    if len(c)>slots: c.popitem(False)
            wait+=end-router; prev=router; now=end+ff
        if s>=cnt: out.append((m,need,wait))
    return np.array(out)
if __name__=='__main__':
    rng=random.Random(1); np.random.seed(1)
    # check on the 12 texts, one and two rows
    for m in(1,2):
        a=[];b=[];d=[]
        for t in range(len(seg)):
            idx=np.where(txt==t)[0]; rt=[real[i] for i in idx]; g1=[[[]]+[[e for e in G['BN',1,L][i][:6].tolist() if not hot[L,e]] for L in range(1,40)] for i in idx]; g2=[draw(r,rng) for r in rt]
            st=[(p,m) for p in range(0,len(rt)-m+1,m)]; a.append(sim(rt,g1,st,16//m,early=False)); b.append(sim(rt,g1,st,16//m)); d.append(sim(rt,g2,st,16//m))
        a,b,d=[np.concatenate(x) for x in(a,b,d)]; print(f'check, 12 texts, {m} row(s): RAM experts {a[:,1].mean():.2f}, wait {a[:,2].mean():.0f}, saved with the real guesses {a[:,2].mean()-b[:,2].mean():.0f}, with drawn guesses {a[:,2].mean()-d[:,2].mean():.0f} us')
    R=collections.defaultdict(dict)
    for l in open(W+'routes_p12k.log',errors='replace'):
        k=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+)((?: \d+:\S+){6})',l)
        if k: L,r,nn,p=map(int,k.groups()[:4]); R[p+r].setdefault(L,[int(x.split(':')[0]) for x in k[5].split()])
    ps=[p for p in sorted(R) if len(R[p])==40]; rt=[R[p] for p in ps]; z=ps.index(12480); print('words',len(ps),'from',ps[0],'written from index',z)
    S=[(int(a),int(b)) for a,b in re.findall(r'SPEC STEP dspark-lazy-prune p12k_on@12480 s=\d+ rows=(\d) keep=(\d)',open(W+'prose_p12k.log',errors='replace').read())]
    warm=[(p,6) for p in range(0,z,6)]; st=warm[:]; p=z
    for m,k in S:
        if p<len(rt): st.append((p,m)); p+=k
    gs=[None]*8
    for name,steps in(('drafted steps as recorded',st),('plain, one row',warm+[(p,1) for p in range(z,len(rt))])):
        a=sim(rt,[[[]]*40]*len(rt),steps,len(warm),early=False); pf=sim(rt,None,steps,len(warm),perfect=True)
        B=[sim(rt,[draw(r,random.Random(s)) for r in rt],steps,len(warm)) for s in range(8)]
        w=a[:,2].mean(); b=np.mean([x[:,2].mean() for x in B]); print(f'{name}: {len(a)} steps, RAM experts {a[:,1].mean():.2f} per step, wait {w:.0f} us; with guesses {b:.0f} (saved {w-b:.0f}, {100*(w-b)/w:.0f} %, {(w-b)/a[:,1].mean():.0f} us per RAM expert); every guess right {pf[:,2].mean():.0f}')
        for m in range(1,7):
            q=a[:,0]==m
            if q.any() and len(set(a[:,0]))>1: print(f'   {m} rows n={q.sum()} RAM experts {a[q,1].mean():.1f} wait {a[q,2].mean():.0f} -> {np.mean([x[q,2].mean() for x in B]):.0f}')
        q=a[:,0]>1
        if q.any(): print(f'   passes with 2 to 6 rows: wait {a[q,2].mean():.0f} -> {np.mean([x[q,2].mean() for x in B]):.0f}')
