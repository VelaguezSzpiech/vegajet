import sys, collections
L=[];
for x in open(sys.argv[1]):
    if x.startswith('launch'): a=x.split(); L.append((int(a[1]),int(a[2]),collections.defaultdict(list)))
    else: g,w,pc,t=map(int,x.split()); L[-1][2][g,w].append(t/1725)
for n,(G,W,d) in enumerate(L):
    if W!=16 or G!=60: continue
    b=len(next(iter(d.values()))); print('launch',n,'barriers',b)
    for i in range(b):
        v=sorted(x[i] for x in d.values()); print('  barrier',i,'us min/10%/median/90%/max', *[f'{v[int(q*(len(v)-1))]:.1f}' for q in (0,.1,.5,.9,1)])
    ends=[max(d[g,w][1] for w in range(16)) for g in range(G)]; print('  group ready (barrier 1)', ' '.join(f'{x:.0f}' for x in ends))
    q=[sum(d[g,w][1] for g in range(G) for w in range(16) if w&3==z)/(G*4) for z in range(4)]; print('  mean by quarter',[round(x,1) for x in q])
