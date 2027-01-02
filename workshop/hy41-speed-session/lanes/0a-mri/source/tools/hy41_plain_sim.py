#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_plain_sim.py DUMP LAYER[,LAYER]   Forecast of the launches of a layer, each with an empty L2 and with its first 1 to 3.5 MB of weights already there.
DUMP: HY41_DUMP of tests/test_hy41_real_arms.cpp. Memory is zero (dense kernels do not care), mixing sites are not simulated.
PLAIN_SIM: copy of irongate/sim whose L2 outlives a launch (emu_keep, emu_warm, emu_early)."""
import ctypes as C, json, os, re, struct, sys, time
SIM = os.environ.get('PLAIN_SIM', '/srv/dev-bulk/builds/hy41/plain/sim'); sys.path.insert(0, SIM)
import numpy as np
import card, isa
from glob import glob
MOD = os.environ.get('MOD', '/srv/dev-bulk/builds/hy41/synth/real24/mod')
L = card.LIB; L.emu_warm.argtypes = [C.c_uint64, C.c_uint64]; L.emu_early.argtypes = [C.c_uint64, C.c_uint64, C.c_double, C.c_double]; L.emu_keep.argtypes = [C.c_int]
def functions():
    out = {}
    for f in sorted(glob(MOD+'/*.hsaco')):
        c = isa.Code(f)
        for k in c.kd: out.setdefault(k, c)
    return out
REC = 4352                                 # one q8s record: 64 rows x 64 columns and its scales
WAVE = {'vj_hy41_q8s_in4': 12*REC, 'vj_hy41_q8s_one_f8x2': 2*REC, 'vj_hy41_q8s_kb_loop': 3*REC, 'vj_hy41_q8s_val': 2*REC}      # bytes one wave reads
def main():
    mem, runs = [], []
    layers = [int(x) for x in sys.argv[2].split(',')]
    for s in open(sys.argv[1]):
        p = s.split()
        if p[1] != '0': continue
        if p[0] == 'MEM': mem.append((int(p[2]), int(p[3])))
        else: runs.append((int(p[2]), p[3], p[4], int(p[5]), int(p[6]), int(p[7]), bytes.fromhex(p[8])))
    mem.sort(); fn = functions(); starts = np.array([m[0] for m in mem], np.uint64)
    def owner(va):
        i = int(np.searchsorted(starts, va, 'right'))-1
        return mem[i] if i >= 0 and mem[i][0] <= va < mem[i][0]+mem[i][1] else None
    skip = ('vj_hy41_site', 'vj_hy41_split_pick', 'vj_hy41_gu', 'vj_hy41_down')      # wait for other cards, or need real expert ids
    tmp = os.environ.get('OUT', SIM)+f'/trace.{os.getpid()}'
    for l in layers:
        for _, k, what, gx, gy, block, ka in [r for r in runs if r[0] == l]:
            if k.startswith(skip): print(f'layer {l:2d} {what:26s} {k[8:]:18s} not simulated'); continue
            own = sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q', ka[:len(ka)//8*8])} - {None})
            segs = [(a, np.zeros((n+4095) & ~4095, np.uint8)) for a, n in own]
            if k == 'vj_hy41_split_first2':                                  # windows of the peers: plain memory here, PCIe time is not modelled
                tx = struct.unpack_from('<2Q', ka, 200)
                segs += [(v, np.zeros(1 << 20, np.uint8)) for v in sorted({v & ~4095 for v in tx if v and not owner(v)})]
            L.emu_keep(0); L.emu_keep(1)
            f = card.launch(fn[k], k, ka, (gx*block, gy, 1), (block, 1, 1), segs, threads=2, save=tmp)
            print(f'layer {l:2d} {what:26s} {k[8:]:18s} {gx:4d}x{block:<4d} {f["us"]:7.2f} us  {f["dram_b"]/1e6:6.2f} MB  alu {100*f["alu"]*1.06/60/(f["us"]*1725):3.0f}%  mem {100*f["dram_b"]/560/(f["us"]*1725):3.0f}%', end='')
            big = [x for x in own if x[1] > 400000]                        # the matrices of this launch, in the order of their segments
            order = [owner(struct.unpack_from('<Q', ka, o)[0]) for o in range(0, len(ka)//8*8, 8)]; big.sort(key=order.index)
            t = card.Stored(tmp)
            for mb in (1, 2, 3, 3.5) if big else ():
                L.emu_keep(0); L.emu_keep(1); left = int(mb*1e6)
                for a, n in big:
                    m = min(left, n); left -= m
                    if m: L.emu_warm(a, m)
                g = t.play([{}])[0]; print(f'  {mb}:{g["us"]:.2f}', end='')
            total = sum(n for _, n in big)
            for mb in (1, 2, 3, 3.5) if big else ():                       # the same bytes, but the first part of EVERY wave's own stretch
                wave = WAVE.get(k)
                if not wave or total <= mb*1e6: continue
                L.emu_keep(0); L.emu_keep(1); part = int(wave*mb*1e6/total) & ~63
                for a, n in big:
                    for o in range(0, n-wave+1, wave): L.emu_warm(a+o, part)
                g = t.play([{}])[0]; print(f'  each {mb}:{g["us"]:.2f}', end='')
            if not big:                                                    # a small launch: how much can be read beside it
                for mb in (1, 2, 3, 4):
                    L.emu_keep(0); L.emu_keep(1); L.emu_early(1 << 44, int(mb*1e6), 200., 4.); g = t.play([{}])[0]; print(f'  +{mb}MB:{g["us"]:.2f}', end='')
            print(flush=True); os.unlink(tmp)
main()
