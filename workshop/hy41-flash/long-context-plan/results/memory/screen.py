#!/usr/bin/env python3
"""CPU-only TP3 arena projection. Run from results/memory, Python 3."""
import csv
import re
from pathlib import Path

M = 1 << 20
logs = Path(__file__).resolve().parents[3] / 'spd/work/cards'
limit = (30772 - 200) * M
router = 41 * 512 * 3072 * 4

def align(n, a=256):
    return (n+a-1)//a*a

def parts(c, q):
    assert 2048 < c <= 1048576 and c % 4 == 0
    tiles = min(c,190464)//4 + (max(c-190464,0)+11)//12
    packed = 12 * align((c//4-512)*{5:1608,8:2376}[q])
    index = 12 * (align(tiles*512)+align(tiles*144))
    local = 30*1024*1152 + 12*(515*4608+64*512) + 2*4608
    # RowAlloc's four speculative rows, not four sessions.
    def rows(n):
        return align(4*align(n,16))
    scratch = sum(map(rows,[514*4,16*4,4*(4800+2*align(tiles)),144*4,8192,6*515*4608]))
    return tiles, packed, index, local, scratch

def private(c,q):
    return sum(parts(c,q)[1:4])

def delta(c,q):
    near = 30*1024*1152 + 12*(512*4608+64*512+512*512)
    return sum(parts(c,q)[1:])-near

def logged(name,c,q):
    text = (logs/name).read_text(errors='replace')
    assert f'context {c}: packed cache q{q}' in text
    assert f'packed cache and selected pools {delta(c,q)/M:.1f} MiB' in text
    def numbers(label):
        return [int(re.search(fr'ROOM card {r}: (\d+) bytes {label}',text)[1]) for r in range(3)]
    return numbers('taken of the arena'),numbers('behind the weights')

anchor,behind = logged('cert-bab54646-deep.log',1048576,5)
small,behind_small = logged('A-short-01.log',32768,8)
diff = delta(1048576,5)-delta(32768,8)
assert [x-y for x,y in zip(behind,behind_small)] == [diff]*3
fixed = [x-private(1048576,5) for x in anchor]
print('Fixed incl. shared workspace, bytes:',fixed)
print('32K overestimate MiB:',[(x+router+private(32768,8)-y)/M for x,y in zip(fixed,small)])
with open('screen.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('kv context slots rank index_tiles packed_B index_B local_B private_B shared_B routers_B need_B margin_B deficit_B'.split())
    for q in (5,8):
        for c in (262144,524288,1048576):
            t,p,i,l,_=parts(c,q)
            extra=router if c<=262144 else 0
            for n in (1,2,4,8):
                margins=[]
                for r,b in enumerate(fixed):
                    need=b+extra+n*(p+i+l)
                    gap=limit-need
                    margins.append(gap)
                    w.writerow([f'Q{q}',c,n,r,t,p,i,l,p+i+l,b,extra,need,gap,max(0,-gap)])
                assert min(margins)==margins[0]
                print(f'| Q{q} | {c} | {n} | '+ ' | '.join(f'{x/M:+.1f}' for x in margins)+' |')
            print('slot MiB:',[round(v/M,3) for v in (p,i,l,p+i+l)])
