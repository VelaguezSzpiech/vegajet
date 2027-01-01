#!/usr/bin/env python3
# ksim.py DUMP MODDIR[,MODDIR] [part of a kernel name ...]   us of every distinct launch (kernel, groups, purpose) with the arguments of the list; contents zero, expert ids set apart.
import os, struct, sys
sys.path.insert(0, '/srv/dev/projects/hy41-flash/ffn/work/cold/sim')
import numpy as np, card, isa
from glob import glob
dump, mods, only = sys.argv[1], sys.argv[2].split(','), sys.argv[3:]
mem, runs = [], {}
for s in open(dump):
    p = s.split()
    if p[0] == 'MEM': mem.append((int(p[2]), int(p[3])))
    else: runs.setdefault((p[3], p[4], p[5], p[6]), [0, p])[0] += 1
mem.sort(); st = np.array([m[0] for m in mem], np.uint64)
def owner(v):
    i = int(np.searchsorted(st, np.uint64(v), 'right'))-1; return mem[i] if i >= 0 and v < mem[i][0]+mem[i][1] else None
fn = {}
for d in mods:
    for f in sorted(glob(d+'/*.hsaco')):
        c = isa.Code(f)
        for k in c.kd: fn.setdefault(k, c)
tot = 0
for (k, what, gx, gy), (n, p) in sorted(runs.items()):
    if only and not any(o in k for o in only): continue
    if 'site' in k or 'pick2' in k or 'gu_' in k or 'down_' in k or 'head' in k or 'screen' in k or 'rk_pick' in k:
        if not only: continue
    b = int(p[7]); ka = bytes.fromhex(p[8]); own = sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q', ka[:len(ka)//8*8])}-{None})
    segs = [(a, np.zeros((z+4095) & ~4095, 'u1')) for a, z in own]
    segs += [(v, np.zeros(1 << 20, 'u1')) for v in sorted({v & ~4095 for v in struct.unpack(f'<{len(ka)//8}Q', ka[:len(ka)//8*8]) if 2 << 40 <= v < 4 << 40})]
    try: r = card.launch(fn[k], k, ka, (int(gx)*b, int(gy), 1), (b, 1, 1), segs, threads=1, par={'fetch': float(os.environ['FE'])})
    except Exception as e: print(k, 'FAILED', str(e)[:150], flush=True); continue
    print(f'{k[8:]:26} {what:16} x{n:3} {gx}x{gy}x{b}  {r["us"]:6.2f} us   {n*r["us"]:7.0f}', flush=True); tot += n*r['us']
print('sum', round(tot))
