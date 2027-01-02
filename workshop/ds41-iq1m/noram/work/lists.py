# keep lists and placements. Fit: fit-code, fit-prose, first half of each of the six domain texts. Test text is never used.
import sys,collections,json
R='/srv/dev/projects/ds41-iq1m/'; sys.path.insert(0,R+'main/src/tools')
from ram_replay import sizes
sz=sizes(R+'meta/iq1s_allocation.txt'); K=[(l,e) for l in range(40) for e in range(384)]
D='code maths prose thinking german tool-calls'.split(); cnt=collections.Counter(); test={}
for d in('fit-code','fit-prose'):
    for x in open(R+f'iq1s/work/splitS/{d}/counts'): a,b,c=map(int,x.split()); cnt[a,b]+=c
for d in D:
    rows=[list(map(int,x.split())) for x in open(R+f'dsdense/work/qual6/place/{d}/trace')]; t0=min(r[0] for r in rows)
    for r in rows:
        if r[0]-t0<400:
            for e in r[2:]: cnt[r[1],e]+=1
    test[d]=[r for r in rows if r[0]-t0>=400]
for t in('test-code','test-prose'): test[t]=[list(map(int,x.split())) for x in open(R+f'iq1s/work/splitS/{t}/trace')]
cap=sum(sz[int(a)] for a,b,_,h in (x.split() for x in open(R+'iq1s/work/place/S315.place')) if h=='1')
def build(room):
    s=set()
    for k in sorted(K,key=lambda k:(-cnt[k],k)):
        if sz[k[0]]<=room: s.add(k); room-=sz[k[0]]
    return s
g=json.load(open('$MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq/pack.json'))['prune']['layers']
L={'k90':build(cap),'k83':build(cap-7_200_000_000),'giga':{(l,e) for l,es in g for e in es},'p8':set(sorted(K,key=lambda k:(-cnt[k],k))[:15360-1229])}; print('never used in the fit text:',sum(cnt[k]==0 for k in K))
for n,s in L.items():
    with open(R+f'noram/work/{n}.place','w') as f:
        for l,e in K: print(l,e,sz[l],int((l,e) in s),file=f)
    print(n,len(s),'experts, fewest in a layer',min(sum((l,e) in s for e in range(384)) for l in range(40)),'missing % held out:',{t:round(100*sum((r[1],e) not in s for r in rs for e in r[2:])/(6*len(rs)),2) for t,rs in test.items()})
