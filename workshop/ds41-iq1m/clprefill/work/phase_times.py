"""Busy time of every card inside each host phase of a tile timeline: python3 phase_times.py FILE.tsv
C lines pair card clock (25 MHz) and host clock (ns) at the start and end of a layer, so packets can be placed on the host clock."""
import sys
from collections import Counter,defaultdict
P=defaultdict(list); C={}; M=defaultdict(list)
for line in open(sys.argv[1]):
    t,s,r,*a=line.split()
    if t=='P' and a[1]!='BARRIER': P[int(s),int(r)].append((int(a[7]),int(a[8])))
    elif t=='C': C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M': M[int(s)].append((a[0],int(a[1])))
host=Counter(); busy=defaultdict(Counter); allidle=Counter()
for s,m in M.items():
    U=[]
    for r in range(3):
        g0,h0,g1,h1=C[s,r]; k=(h1-h0)/(g1-g0); iv=sorted((h0+(a-g0)*k,h0+(b-g0)*k) for a,b in P[s,r]); u=[]
        for a,b in iv:
            if u and a<=u[-1][1]: u[-1][1]=max(u[-1][1],b)
            else: u.append([a,b])
        U.append(u)
    allu=[]
    for a,b in sorted(x for u in U for x in u):
        if allu and a<=allu[-1][1]: allu[-1][1]=max(allu[-1][1],b)
        else: allu.append([a,b])
    for (n,a),(_,b) in zip(m,m[1:]):
        host[n]+=(b-a)/1e6; cut=lambda u:sum(max(0,min(y,b)-max(x,a)) for x,y in u)/1e6
        for r in range(3): busy[r][n]+=cut(U[r])
        allidle[n]+=(b-a)/1e6-cut(allu)
print('%-11s %8s | busy ms per card          | no card busy'%('phase','host ms'))
for n in host: print('%-11s %8.1f | %s | %.1f'%(n,host[n],' '.join('%8.1f'%busy[r][n] for r in range(3)),allidle[n]))
print('%-11s %8.1f | %s | %.1f'%('all',sum(host.values()),' '.join('%8.1f'%sum(busy[r].values()) for r in range(3)),sum(allidle.values())))
