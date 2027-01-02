from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/release/work/ten100.xSt4H2')
from routes import parse,ff
q=Path(sys.path[0])
def grouped(values,m):
    mask=[0]*512
    for i,e in enumerate(values):mask[e]|=1<<(i//10)
    gather=[];base={};words=[];items=[]
    for i,e in enumerate(values):
        assert 205*i//2048==i//10
        b=mask[e]
        v=(b&((1<<(i//10))-1)).bit_count()
        if v==0:
            packed=sum(k<<(8*(b&((1<<k)-1)).bit_count()) for k in range(4) if (b&(1<<k)))
            base[e]=len(items)
            words.append((e,packed,b.bit_count(),len(items)))
            items.extend([(e,(packed>>(8*k))&255) for k in range(b.bit_count())])
        gather.append(base[e]+v)
    assert len(items)==m*10 and len(words)<=m*10
    assert len(set(gather))==len(gather)
    assert [items[i] for i in gather]==[(e,i//10) for i,e in enumerate(values)]
for m in (1,2,3,4):
 n=0
 for j,(width,r,lg,z,zs) in enumerate(parse(q/'route.bin')):
    for layer,t in enumerate(ff):
        if t=='E':
            grouped(r[layer,:m].flatten().tolist(),m)
            n+=m*10
 for step in (0,1,7,10,99):
    grouped([int((row*step+x)%512) for row in range(m) for x in range(10)],m)
 print('PASS',m,n,'real edges and 5 constructed matrices')
