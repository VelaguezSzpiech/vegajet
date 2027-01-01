"""Reconstruct the native ticket map from the archived private HTTP server."""
from collections import defaultdict
from statistics import median
import re
from audit import bulk
for width in (2,4):
    groups=defaultdict(list)
    previous=()
    end=0
    data=(bulk/f'slothttp{width}a1/server.log').read_text()
    for epoch,count,start,stop,rows in re.findall(r'^HY41SLOT STEP epoch=(\d+) count=(\d+) begin_ns=(\d+) end_ns=(\d+) rows=(\S+)',data,re.M):
        rows=[tuple(map(int,x.split(':'))) for x in rows.split(',')]
        tickets=tuple(x[:3] for x in rows)
        n=int(count)
        assert len(rows)==n and int(stop)>int(start)>=end
        state='stable' if previous==tickets else 'grow' if len(previous)<n else 'drain' if len(previous)>n else 'replace'
        elapsed=(int(stop)-int(start))/1e6
        groups[n,state].append(elapsed)
        print(width,epoch,n,state,','.join(str(x[2]) for x in rows),f'{elapsed:.6f}')
        previous=tickets
        end=int(stop)
    for (n,state),x in sorted(groups.items()):
        print(f'width={width} n={n} {state:6} samples={len(x)} median={median(x):.4f} mean={sum(x)/len(x):.4f} ms')
    scalar=merged=route=0
    for (n,state),x in groups.items():
        if state!='stable':
            scalar+=len(x)*3*597*n
            merged+=len(x)*3*(79 if n==1 else 445)
        if width==4:
            route+=len(x)*3*12*(5*n+1)
    actual=int(re.search(r'address check: (\d+) launches PASS',data)[1])
    assert scalar+merged+route==actual
    print('checks',width,'scalar',scalar,'merged',merged,'route',route,'total',actual)
