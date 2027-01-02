"""Steps of prose1: times by rows for both arms (costs_old.txt, costs_new.txt), the gain cut into times and mix, and bounds on p12k from what the four passes know about each position."""
import re,sys
from statistics import mean
L=open('../cards/prose1.log',errors='replace').read()
P={}
for a,p,s,r,k,w,t,d in re.findall(r'SPEC STEP (dspark-lazy-prune(?:-new)?) \S+@(\d+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms target=([\d.]+)ms.*? drafted=(\d)',L):
    if p=='12672': continue
    q=P.setdefault((a[17:] or 'old',p),[])
    if s=='1': q.append([])
    q[-1].append((int(r),int(k),float(w),float(t),int(d)))
P={('new' if k[0] else 'old',k[1]) if k[0]!='old' else k:v for k,v in P.items()}
allst={a:[s for (b,p),v in P.items() if b==a for run in v for s in run] for a in('old','new')}
dr={a:mean(s[2]-s[3] for s in allst[a] if s[4]) for a in allst}
for a,v in allst.items():
    print(a,'steps',len(v),'words',sum(s[1] for s in v),'drafted steps',sum(s[4]>0 for s in v),'rows 1 after a draft',sum(s[4]>0 and s[0]==1 for s in v),'draft and host around it %.2f ms'%dr[a],'mean wall by rows',[round(mean(s[2] for s in v if s[0]==r),2) for r in range(1,7)])
    with open(f'costs_{a}.txt','w') as f:
        for r in range(1,7):
            c=[s[2]-(dr[a] if s[4] else 0) for s in v if s[0]==r]; f.write(f'{r} {len(c)} '+' '.join(f'{x:.3f}' for x in c)+'\n')
M={a:{r:mean(s[2] for s in v if s[0]==r) for r in range(1,7)} for a,v in allst.items()}
n={a:[sum(s[0]==r for s in v) for r in range(1,7)] for a,v in allst.items()}; words={a:sum(s[1] for s in v) for a,v in allst.items()}
ms=lambda mix,t:sum(n[mix][r-1]*M[t][r] for r in range(1,7))/words[mix]
print('ms per word: old steps old times %.3f | old steps NEW times %.3f | new steps new times %.3f | new steps OLD times %.3f'%(ms('old','old'),ms('old','new'),ms('new','new'),ms('new','old')))
# p12k: words are the same in all passes, so a step starting at word i tells how many drafted words are right there (or a lower limit if all rows were kept)
for p in('12480','12864'):
    lo={};hi={}; tr=[]
    for a in('old','new'):
        for run in P[(a,p)]:
            i=0; use=0
            for r,k,w,t,d in run:
                if r>1:
                    lo[i]=max(lo.get(i,0),k-1); hi[i]=min(hi.get(i,5),k-1 if k<r else 5)
                i+=k
            tr.append((a,i,sum(s[2] for s in run)))
    N=tr[0][1]; assert all(x[1]==N for x in tr),tr
    bad=[i for i in lo if lo[i]>hi[i]]
    D=dr['new']; c={r:mean(s[2]-(D if s[4] else 0) for s in allst['new'] if s[0]==r) for r in range(1,7)}
    def best(unk):       # knows the right words before it chooses; unk = right words where no pass ever looked beyond the known
        T=[0.]*(N+1)
        for i in range(N-1,-1,-1):
            g=(lo.get(i,0) if unk==0 else hi.get(i,5)); T[i]=min([c[1]+T[i+1]]+[D+c[k+1]+T[min(N,i+min(k,g)+1)] for k in range(1,6)])
        return T[0]/N
    def rule(kmin,unk): # today's steps are not replayed here: at least kmin drafted words are always checked, otherwise the best choice is unknown; fixed kmin rows only
        i=0;t=0
        while i<N: g=lo.get(i,0) if unk==0 else hi.get(i,5); t+=D+c[kmin+1]; i+=min(kmin,g)+1
        return t/N
    now=mean(x[2]/N for x in tr if x[0]=='new')
    print(f'p12k@{p}: {N} words, positions known {len(lo)}, contradictions {len(bad)}; new arm {now:.2f} ms/word; perfect knowledge {best(1):.2f} (unknown = right) to {best(0):.2f} (unknown = wrong); fixed depth '+', '.join(f'{k}: {rule(k,1):.2f}..{rule(k,0):.2f}' for k in(1,2,3,5)))
