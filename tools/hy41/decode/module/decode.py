# SPDX-License-Identifier: AGPL-3.0-only
"""Decode merged host packets independently of the C++ layout helpers."""
from collections import defaultdict
from pathlib import Path
import json
import os
import struct
import subprocess


def decode(enabled):
    env = os.environ.copy()
    env.pop('VJ_HY41_SCREEN_ROWS', None)
    if enabled:
        env['VJ_HY41_SCREEN_ROWS'] = '1'
    raw = subprocess.check_output(['./shapes'], env=env, text=True)
    Path(f'packets-{enabled}.txt').write_text(raw)
    groups = defaultdict(list)
    for line in raw.splitlines():
        p,c,m,name,gx,gy,block,fence,blob = line.split()
        assert (gy,block) == ('1','256')
        groups[int(p),int(c),int(m)].append((name,int(gx),int(fence),bytes.fromhex(blob)))
    assert len(groups) == 72
    return groups


def main():
    off, on = decode(False), decode(True)
    result = []
    for (p,c,m), packets in on.items():
        stock = off[p,c,m]
        active = p >= 655360
        assert len(stock) == m and len(packets) == m+active
        rows = []
        for j,(name,gx,fence,ka) in enumerate(stock):
            assert (name,gx,fence)==('vj_hy41_stripe_scan',60,int(j==0))
            own = (p+j)//4
            t0,n0 = c*15872,15872
            n = n0+(own-47616+2-c)//3
            tmp = 0x200000000+j*0x1000000
            words = struct.unpack('<14Q3If6I',ka)
            assert words[5:9]==(0x400000000,0x100000000,0,0)
            assert words[12:]==(tmp,0x300000000+j*65536,n,own,0,16.,t0,n0,47616,c,65535,0)
            rows.append((tmp,t0,n0,n,16.))
            if active:
                assert packets[j+1]==('vj_hy41_far_refine',60,fence,ka)
        grid = 0
        if active:
            name,grid,fence,ka = packets[0]
            assert (name,grid,fence)==('vj_hy41_far_screen_rows',(rows[-1][3]+255)//256,1)
            assert len(ka)==112 and struct.unpack_from('<Q',ka)==(0x100000000,)
            assert struct.unpack_from('<II',ka,104)==(m,0)
            assert [struct.unpack_from('<QIIIf',ka,8+24*j) for j in range(m)]==rows
            assert not any(ka[8+24*m:104])
        else:
            assert packets==stock
        result.append(dict(position=p,rank=c,width=m,screen_groups=grid,rows=rows))
    Path('shapes.json').write_text(json.dumps(result,indent=2))
    print('PASS 72 paired shapes; 60 enabled, 12 below cutoff; grids',sorted({x['screen_groups'] for x in result}))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    main()
