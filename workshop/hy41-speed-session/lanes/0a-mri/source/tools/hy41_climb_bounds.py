# SPDX-License-Identifier: AGPL-3.0-only
"""Check every down launch against the loader allocations, not just the sampled layers."""
import os,struct
from pathlib import Path
for k in (2,3,4):
    p=Path(os.environ['HY_BUILDS'])/f'split9/krow/e{k}.txt'
    regions=[]; seen=set()
    for line in p.open():
        a=line.split()
        if a[0]=='MEM':
            base,n=map(int,a[2:]); regions.append((base,base+n))
        elif 'down_rows' in a[3]:
            layer=int(a[2]); seen.add(layer)
            *ptr,stride,step,rows,abi=struct.unpack('<7Q4I',bytes.fromhex(a[8]))
            assert rows==k and abi==0x44524f57 and a[5:8]==['60','1','1024']
            assert stride==1536*2*(98 if layer<8 else 110 if layer<19 else 136)
            for x,n in zip(ptr,[512*stride,520,k*32768,k*64,24*64*4*256,96,((k-1)*step+1536)*4]):
                assert x and any(lo<=x and x+n<=hi for lo,hi in regions),(k,layer,x,n)
    assert seen==set(range(1,42))
    print('PASS',k,len(seen),'layers, all down pointers in bounds')
