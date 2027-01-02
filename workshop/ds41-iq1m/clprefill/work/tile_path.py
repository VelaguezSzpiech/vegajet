"""Critical path of a traced prompt: python3 tile_path.py FILE.tsv BUILD > pos1200_tile.txt   (same line format as catalogs/critpath)
Walks back from the end of the prompt over all three cards. Every microsecond belongs to one launch or to one gap, so the parts add up to the prompt.
A launch that started when the one before it on its card ended waited for that one; else for the launch of any card that ended last before it.
A one-group copy (stamp or wait for another card) longer than 3 us is a wait: the path goes on with the card that ended last before its end.
Gaps between launches carry the host phase in which they lie."""
import sys
from bisect import bisect_right
from collections import Counter,defaultdict
P=defaultdict(list); C={}; M=[]
for line in open(sys.argv[1]):
    t,s,r,*a=line.split()
    if t=='P' and a[1]!='BARRIER': P[int(s),int(r)].append((a[1].replace('vj_ds41_tile_','').removesuffix('@vram'),int(a[2])*int(a[3]),int(a[7]),int(a[8])))
    elif t=='C': C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M': M.append((int(a[1]),a[0]))
M.sort(); T0,T1=M[0][0],M[-1][0]; when=[m for m,_ in M]
Q=[[] for _ in range(3)]
for (s,r),v in P.items():
    g0,h0,g1,h1=C[s,r]; k=(h1-h0)/(g1-g0)
    Q[r]+=[(h0+(a-g0)*k,h0+(b-g0)*k,n,x) for n,x,a,b in v]
for q in Q: q.sort()
E=[[p[1] for p in q] for q in Q]
def last(r,t): # last launch of card r that ended by t
    i=bisect_right(E[r],t+300)-1
    while i>=0 and Q[r][i][0]>=t: i-=1 # always one step back in time
    return i if i>=0 else None
out=Counter(); cards=Counter(); t=T1; cur=None
def gap(a,b):
    while b>a:
        i=bisect_right(when,b-1)-1; lo=max(a,when[i]) if i>=0 else a
        out['host '+(M[i][1] if i>=0 else 'before')]+=b-lo; b=lo
while t>T0:
    if cur is not None and cur[1]>0 and t-E[cur[0]][cur[1]-1]<3000 and Q[cur[0]][cur[1]-1][0]<t: r,i=cur[0],cur[1]-1 # queue order
    else:
        c=[(E[r][i],r,i) for r in range(3) for i in [last(r,t)] if i is not None and (cur is None or (r,i)!=cur)]
        if not c: gap(T0,t); break
        _,r,i=max(c)
    a,b,n,x=Q[r][i]; b=min(b,t); a=max(a,T0)
    if t>b: gap(max(b,T0),t)
    if b<=T0: break
    if n=='copy' and x<=256 and b-a>3000:
        c=[(E[z][j],z,j) for z in range(3) if z!=r for j in [last(z,b-1)] if j is not None]
        e,z,j=max(c)
        if a<e<b: out['flag wait for card']+=b-e; t=e; cur=None; continue
    out['kernel rP '+n]+=b-a; cards[r]+=b-a; t=a; cur=(r,i)
out.pop('host end',None) # writing the trace between two windows
win=sum(b-a for (a,n),(b,_) in zip(M,M[1:]) if n!='end')/1e3
tot=sum(out.values())/1e3
print(f'# trace {sys.argv[1]} build {sys.argv[2] if len(sys.argv)>2 else "?"}\nsteps=1 step={tot:.0f} us of {win:.0f} us, parts add up to {tot:.0f} us; path on card 0/1/2 {" ".join("%.0f"%(cards[r]/1e3) for r in range(3))} us')
for n,v in out.most_common(): print('%10.1f us  %5.1f%%  %s'%(v/1e3,v/10/tot,n))
