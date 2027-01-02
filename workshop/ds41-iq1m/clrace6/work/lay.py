"""lay.py TRACE ROWS ARM [LAYERS]: per launch median/mean of the pure time, start and wait by position in a layer class"""
import sys,collections,statistics as st
F,R,ARM=sys.argv[1],int(sys.argv[2]),sys.argv[3]; L=[int(a) for a in (sys.argv[4] if len(sys.argv)>4 else '7,8').split(',')]
src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read()
sys.argv=['d',F,str(R),ARM]; exec(src)
B=[build(x) for x in res]
for l in L:
    print('== layer',l)
    t0=[min(k.s for k in b[8][0,l,'chain']) for b in B]
    for r in (0,1,2):
        for part in('chain','routed'):
            c=[b[8][r,l,part] for b in B]; n=min(map(len,c))
            for i in range(n):
                k=c[0][i]; print(f"c{r} {part[0]} {i:2d} {st.median(x[i].s-t for x,t in zip(c,t0)):7.1f} {st.median(x[i].e-t for x,t in zip(c,t0)):7.1f} pure {st.median(b[2][x[i]] for b,x in zip(B,c)):6.1f} {k.n} barrier={k.hdr>>8&1} [{B[0][3].get(k)}]")
tot=collections.Counter(); num=collections.Counter()
for b in B:
    for k in b[0]: tot[k.r,k.n]+=b[2][k]/len(B); num[k.r,k.n]+=1/len(B)
for r in(0,1,2):
    print('-- card',r,round(sum(v for (a,n),v in tot.items() if a==r and 'p2p_wait' not in n)))
    for (a,n),v in tot.most_common():
        if a==r and v>40: print(f'{v:7.0f} {num[a,n]:6.1f} {v/num[a,n]:6.1f} {n}')
