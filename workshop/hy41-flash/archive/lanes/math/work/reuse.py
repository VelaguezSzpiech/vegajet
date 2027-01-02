# Read completed reference routes only, count exact expert rereads removable by grouping.
from collections import defaultdict, Counter
from pathlib import Path
import sys

def expert_bytes(l):
    g = 66 if l<=5 else 82 if l<=15 else 98 if l<=18 else 110 if l<=29 else 136
    u = 98 if l==15 else g
    d = 98 if l<=7 else 110 if l<=18 else 136
    return (g+u+d)*1536*1536//256

def run(path):
    rows=defaultdict(list)
    with path.open() as f:
        next(f)
        for line in f:
            l,p,t,*ids=map(int,line.split()); assert len(ids)==len(set(ids))==16
            assert p==len(rows[l]);rows[l].append(ids)
    n=len(rows[1]);assert len(rows)==41 and all(len(v)==n for v in rows.values())
    print(path.name,n,'positions, bytes/step',16*sum(expert_bytes(l) for l in rows))
    for m in [2,4,8,16,32]:
        base=saved=0; hist=Counter(); count=0
        for l,v in rows.items():
            b=expert_bytes(l)
            for i in range(0,n-m+1,m):
                c=Counter(k for r in v[i:i+m] for k in r);hist.update(c.values())
                saved += (m*16-len(c))*b;base+=m*16*b;count+=1
        mb=saved/1e6/(count/41*m)
        print('M=%d DERIVED %.1f%% savings %.1f MB/token read floor %.1f us/token. multiplicities'%(m,saved/base*100,mb,mb/2.52),sorted(hist.items()))
for arg in sys.argv[1:]:run(Path(arg))
