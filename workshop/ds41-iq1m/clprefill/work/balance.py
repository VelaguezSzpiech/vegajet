"""What even load and hidden exchange would give, from traced launch times: python3 balance.py FILE.tsv
A copy or reduce_dir counts as exchange, every other launch as compute. Overlapping launches of a card count once, compute first."""
import sys
from collections import defaultdict
P=defaultdict(list);C={};M=defaultdict(list)
for l in open(sys.argv[1]):
    t,s,r,*a=l.split()
    if t=='P' and a[1]!='BARRIER':P[int(s),int(r)].append((a[1].replace('vj_ds41_tile_',''),int(a[7]),int(a[8])))
    elif t=='C':C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M':M[int(s)].append((a[0],int(a[1])))
def union(v):
    n=0;e=-1
    for a,b in sorted(v):
        if b>e:n+=b-max(a,e);e=b
    return n
T=defaultdict(lambda:[[0,0,0],[0,0,0],0.,0.,0.]) # compute, busy, wall, sum of layer maxima busy, sum of layer means busy
for s,m in M.items():
    for (ph,a),(_,b) in zip(m,m[1:]):
        t=T[ph];t[2]+=b-a;B=[]
        for r in range(3):
            g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0);all_=[];co=[]
            for n,x,y in P[s,r]:
                x,y=max(a,h0+(x-g0)*k),min(b,h0+(y-g0)*k)
                if y>x:
                    all_.append((x,y))
                    if n not in('copy','reduce_dir','stamp','kfd_memcpy_u32'):co.append((x,y))
            t[0][r]+=union(co);u=union(all_);t[1][r]+=u;B.append(u)
        t[3]+=max(B);t[4]+=sum(B)/3
f=lambda v:'/'.join('%.0f'%(x/1e6) for x in v);W=[0]*5;cm=[0]*3;bs=[0]*3
print('phase      wall | compute per card | compute+exchange per card | slowest card per layer | even spread per layer')
for p,t in T.items():
    print('%-10s %5.0f | %s | %s | %.0f | %.0f'%(p,t[2]/1e6,f(t[0]),f(t[1]),t[3]/1e6,t[4]/1e6));W[2]+=t[2];W[3]+=t[3];W[4]+=t[4]
    for r in range(3):cm[r]+=t[0][r];bs[r]+=t[1][r]
print('all        %.0f | %s | %s | %.0f | %.0f'%(W[2]/1e6,f(cm),f(bs),W[3]/1e6,W[4]/1e6))
w=W[2]/1e6;print('A even load in every phase, barriers and gaps as now: %.0f ms (-%.0f)'%(w-(W[3]-W[4])/1e6,(W[3]-W[4])/1e6))
print('B load as now, no gap and no waiting between phases (slowest card overall): %.0f ms (-%.0f)'%(max(bs)/1e6,w-max(bs)/1e6))
print('C even load, no gap, exchange not hidden: %.0f ms (-%.0f)'%(sum(bs)/3e6,w-sum(bs)/3e6))
print('D load as now, exchange fully hidden behind compute, no gap: %.0f ms (-%.0f)'%(max(cm)/1e6,w-max(cm)/1e6))
print('E even load, exchange fully hidden, no gap: %.0f ms (-%.0f) = %.0f tok/s'%(sum(cm)/3e6,w-sum(cm)/3e6,1200/(sum(cm)/3e9)))
