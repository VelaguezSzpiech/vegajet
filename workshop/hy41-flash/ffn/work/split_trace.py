# per part: sum, max-card, min-card, per layer spread, from the MRI lines of a whole-step trace
import re,sys,collections as C
d=C.defaultdict(dict)
for l in open(sys.argv[1]):
    m=re.match(r"MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)",l)
    if m: d[m[2]].setdefault(int(m[1]),{})[int(m[3])]=(float(m[4]),int(m[5]))
rows=[]
for p,L in d.items():
    mx=sum(max(v[0] for v in c.values()) for c in L.values()); mn=sum(min(v[0] for v in c.values()) for c in L.values())
    n=sum(max(v[1] for v in c.values()) for c in L.values()); per=[sum(c.get(k,(0,0))[0] for c in L.values()) for k in range(3)]
    rows.append((mx,mn,n,per,p,len(L)))
print("part max-card-sum min-card-sum launches layers per-card")
for mx,mn,n,per,p,k in sorted(rows,reverse=True): print(f"{p:16s}{mx:8.0f}{mn:8.0f}{n:5d}{k:4d}  "+" ".join(f"{x:7.0f}" for x in per))
print("total",sum(r[0] for r in rows),[sum(r[3][k] for r in rows) for k in range(3)])
