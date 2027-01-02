from pol import *
B,C=2.25,.12
for a,b in ((100,100),(100,61),(70,61),(61,61),(54,54)):
    V=[0]+[V8[1]*a/100]+[v*b/100 for v in V8[2:]]; o=[]
    for w in (2,3,4,6):
        U=[v if i<=w else 1e6 for i,v in enumerate(V)]; r=run(PROSE,U,B,C); o.append('up to %d rows %.1f (%.2f/step)'%(w,r[0],r[1]))
    print(a,b,' | '.join(o),flush=True)
