"""Reconstruct the original compact map, compare semantic (row, expert) references."""
from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/release/work/ten100.xSt4H2')
from routes import parse,ff
q=Path(sys.path[0])
stats={}
for m in (1,2,3,4,6,8,10,12):
 distinct=[];n=0
 for j,(width,r,lg,z,zs) in enumerate(parse(q/'route.bin')):
    if j==0 and m==3:
        (Path('captured.bin')).write_bytes((q/'rbias.bin').read_bytes()+lg[:3].tobytes())
    if m>width:continue
    for layer,t in enumerate(ff):
        if t!='E':continue
        row=r[layer,:m]
        assert row.min()>=0 and row.max()<512
        seen={}
        for i,e in enumerate(row.flatten().tolist()):
            seen.setdefault(e,[]).append((i//10,i))
        dst=[];index={}
        for e,v in sorted(seen.items()):
            for u,ix in v:
                index[ix]=len(dst)
                dst.append((e,u))
        assert len(dst)==m*10
        direct=[(e,p//10) for p,e in enumerate(row.flatten().tolist())]
        assert [dst[index[i]] for i in range(len(dst))]==direct
        distinct.append(sum((len(g)+3)//4 for g in seen.values())/(m*10))
        n+=len(dst)
 stats[m]=dict(items=n,mean_grouped_ratio=float(np.mean(distinct)))
 print(m,'rows',n,'expert slots verified, grouped fractions',round(np.mean(distinct),4))
Path('tokens.json').write_text(json.dumps(stats))
