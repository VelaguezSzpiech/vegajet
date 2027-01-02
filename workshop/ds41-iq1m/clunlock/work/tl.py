import sys,collections
L=[l.split() for l in open(sys.argv[1])]
steps=[l for l in L if l[0]=='S']; n=len(steps)
agg=collections.defaultdict(float); busy=collections.Counter()
for S in steps[1:]:
    sid=S[1]; C={int(l[2]):(int(l[3]),int(l[4])) for l in L if l[0]=='C' and l[1]==sid}
    D=[]
    for l in L:
        if l[0]=='D' and l[1]==sid:
            r=int(l[2]); h,g=C[r]; f=lambda t:(h-(g-int(t))*40-int(S[4]))/1000
            D.append((f(l[8]),f(l[9]),r,l[4].replace('vj_ds41_iq1m_',''),l[5]))
    D.sort()
    for a,b,r,k,x in D: agg[(r,k)]+=b-a; busy[r]+=b-a
if len(sys.argv)>2:
    lo,hi=map(float,sys.argv[2:4])
    for a,b,r,k,x in D:
        if lo<=a<hi: print(f"{a:9.1f} {b:9.1f} {b-a:6.1f} {'   '*r}r{r} {k} {x}")
m=len(steps)-1
print({r:round(v/m) for r,v in busy.items()})
for r in range(3):
    print('rank',r); 
    for (q,k),v in sorted(agg.items(),key=lambda t:-t[1]):
        if q==r: print(f"   {v/m:8.0f} us {k}")
