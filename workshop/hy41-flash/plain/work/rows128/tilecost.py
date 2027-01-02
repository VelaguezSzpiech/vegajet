"""tilecost.py   expert launches, us a token at 64 and 128 rows: real routes (golden, long text), one-card times v7-64-c0 and v7-128-c0 (layer 30, IQ4_XS, MEASURED): straight line in the number of tiles per class.
keep: every token stays in the order group (tiles of 8 and 4, or of 2 and 1) it has in its own half of 64 rows, so the bits of 64 rows for a format whose two groups differ."""
import sys; sys.path.insert(0,'/srv/dev/projects/hy41-flash/decode3/work/experts64'); import numpy as np
from data import ids,tiles,counts,ONE,gf,uf,df
r=ids(); C={}
for d in ('up','down'):
    for T in (8,4,2,1):
        a,b=[(n,(x+y)/2) for N,q,t,n,x,y in ONE if q==d and t==T]; s=(b[1]-a[1])/(b[0]-a[0]); c=a[1]-s*a[0]
        if c<0 or T<4: c=0; s=(a[1]+b[1])/(a[0]+b[0])
        C[d,T]=(c,s)
print('cost (start, us a tile):',{k:tuple(round(v,2) for v in w) for k,w in C.items()})
cost=lambda d,t: sum(C[d,T][0]*(n>0)+C[d,T][1]*n for T,n in zip((8,4,2,1),t))
def keep(l,p):
    h=[counts(r,l,q,64) for q in (p,p+64)]; A=np.zeros(512,int); B=np.zeros(512,int)
    for c in h:
        m=c&7; b=(m==1)|(m==2); A+=np.where(b,c-m,c); B+=np.where(b,m,0)
    t=tiles(A); 
    # leftovers of 1 or 2 in group A (two halves together) go into a tile of 4 with empty slots
    m=A&7; t=np.array([t[0],t[1]+((m==1)|(m==2)).sum(),0,0]); t[2]+=(B//2).sum(); t[3]+=(B&1).sum(); return t
P=range(0,len(r)-127,128); S={k:np.zeros(4) for k in ('64','128','keep')}; U={}
for d in ('up','down'):
    v=dict.fromkeys(S,0.)
    for l in range(1,42):
        f=1.
        for p in P:
            a=[tiles(counts(r,l,q,64)) for q in (p,p+64)]; b=tiles(counts(r,l,p,128)); k=keep(l,p) if ((d=='up' and l>=19) or (d=="down" and l>=19)) else b
            v['64']+=sum(cost(d,x) for x in a); v['128']+=cost(d,b); v['keep']+=cost(d,k)
            if d=='up': S['64']+=sum(a); S['128']+=b; S['keep']+=k
    n=len(P)*128; U[d]=v; print(d,{k:round(x/n,1) for k,x in v.items()},'us a token on this model; 128/64 = %.3f, keep/64 = %.3f'%(v['128']/v['64'],v['keep']/v['64']))
print('tiles of 8 4 2 1 for 128 tokens, 41 layers:',{k:(x/len(P)).round().astype(int).tolist() for k,x in S.items()},len(P),'batches of 128')
