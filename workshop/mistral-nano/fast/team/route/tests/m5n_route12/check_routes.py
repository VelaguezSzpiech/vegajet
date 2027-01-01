#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Check every eligible captured route against a stable expert sort and all 12-bit masks."""
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from routes import parse, ff


def check(ids):
    edges = len(ids)
    mask = {}
    for i, e in enumerate(ids):
        bit = 1 << (i // 10)
        assert 0 <= e < 512 and not mask.get(e, 0) & bit
        mask[e] = mask.get(e, 0) | bit
    meta = {}
    local = [0]*8
    totals = [0]*16
    for e, bits in mask.items():
        totals[8+e//64] += (bits.bit_count() << 24) + (((bits.bit_count()+3)//4) << 16)
    for e in sorted(mask):
        w = e//64
        meta[e] = (local[w] | mask[e]) + sum(totals[w:w+8])
        count = mask[e].bit_count()
        local[w] += (count << 24) + (((count+3)//4) << 16)
    p = sum(totals[8:16])  # virtual expert 512
    assert p >> 24 == edges
    groups = (p >> 16) & 255
    items = [None]*groups
    seq = sorted(range(edges), key=ids.__getitem__)
    for i, e in enumerate(ids):
        u = meta[e]
        rank = (u & ((1 << (i//10))-1)).bit_count()
        pos = (u >> 24) + rank
        g = ((u >> 16) & 255) + rank//4
        assert seq[pos] == i
        if rank % 4 == 0:
            assert items[g] is None
            items[g] = (e, pos, min(4, (u & 4095).bit_count()-rank))
        expert, start, n = items[g]
        assert expert == e and pos-start == rank % 4 < n
    assert sum(it[2] for it in items) == edges
    return groups


for b in range(1, 4096):
    for rank, row in enumerate(i for i in range(12) if b >> i & 1):
        assert ((b | 0x78780000) & ((1 << row)-1)).bit_count() == rank
        assert rank//4 < (b.bit_count()+3)//4
print('PASS all 4095 nonempty row masks')
counts = {m: [0, 0] for m in range(2, 13)}
wrote = False
for width, r, lg, _, _ in parse(root/'route.bin'):
    if width >= 12 and not wrote:
        Path('real12.bin').write_bytes((root/'rbias.bin').read_bytes()+lg[:12].tobytes())
        Path('ties12.bin').write_bytes(bytes(13*512*4))
        wrote = True
    for layer, kind in enumerate(ff):
        if kind != 'E':
            continue
        ids = r[layer].flatten().tolist()
        for m in range(2, min(width,12)+1):
            counts[m][0] += 10*m
            counts[m][1] += check(ids[:10*m])
for m, (n, groups) in counts.items():
    assert n and wrote
    print(f'PASS M={m} real edges={n} groups={groups} fraction={groups/n:.5f}')
print('PASS total real prefix edges',sum(x[0] for x in counts.values()))
