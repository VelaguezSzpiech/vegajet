#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_trips_sim.py DUMP MOD NEW.hsaco [SEEDS [KERNEL...]]   every kernel NAME_t of NEW against NAME of the live modules: launches of the real list (HY41_DUMP of
tests/test_hy41_real_arms.cpp, one per grid), random finite contents, every buffer compared bit by bit, forecast with one simulator thread."""
import glob, os, struct, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
dump, mod, new = sys.argv[1], sys.argv[2], isa.Code(sys.argv[3]); seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 1; only = sys.argv[5:]
mem, runs = [], {}
for s in open(dump):
    p = s.split()
    if p[1] != '0': continue
    if p[0] == 'MEM': mem.append((int(p[2]), int(p[3])))
    else: runs.setdefault((p[3], p[5], p[4]), [0, p])[0] += 1
mem.sort(); starts = np.array([m[0] for m in mem], np.uint64)
def owner(v):
    i = int(np.searchsorted(starts, np.uint64(v), 'right'))-1
    return mem[i] if i >= 0 and mem[i][0] <= v < mem[i][0]+mem[i][1] else None
old = {}
for f in sorted(glob.glob(mod+'/*.hsaco')):
    c = isa.Code(f)
    for k in c.kd: old.setdefault(k, c)
def fill(rng, name, n, odd):
    n4 = (n+4095) & ~4095
    if n > 100_000 and 'argmax' not in name:                      # weights: bytes whose FP16 pairs are finite; the FP16 cache too
        w = rng.integers(0, 65536, n4//2, dtype=np.uint16) & 0xbfff
        return w.view(np.uint8)
    x = rng.standard_normal(n4//4).astype(np.float32)
    if odd: k = rng.integers(0, len(x), len(x)//5); x[k] = rng.choice(np.array([0., -0., 1e-40, 3., 3., -200., 50.], np.float32), len(k))
    return x.view(np.uint8)
def check(x, y, z, tag):                                        # cell_check of core/hy41_layout.hpp
    r = lambda v, n: (v << n | v >> (32-n)) & 0xffffffff
    q = x ^ r(y, 7) ^ r(z, 13); return (tag << 16 | (q ^ q >> 16) & 0xffff) & 0xffffffff
def exchange(ka, seg, rng, fault):                             # valid cells of both peers, places for what is sent; fault 1: an earlier failure
    q = struct.unpack_from('<7Q2I', ka); me, tag = q[7], q[8]
    for c in range(3):
        if c == me: continue
        seg[q[c]] = np.zeros(1 << 16, np.uint8)
        v = rng.standard_normal((1024, 3)).astype(np.float32).view(np.uint32); w = np.zeros((1024, 4), np.uint32); w[:, :3] = v
        w[:, 3] = [check(int(a), int(b), int(d), tag) for a, b, d in v]; a, n = owner(q[3+c]); seg[a][q[3+c]-a:q[3+c]-a+16384] = w.view(np.uint8).ravel()
    a, n = owner(q[6]); seg[a][q[6]-a:q[6]-a+4] = np.array([fault], np.uint32).view(np.uint8)
lost = os.environ.get('HY41_LOST')                              # DIR: a peer's cell never comes; copies of both modules there with a limit of 0 ticks instead of 5,000,000
def short(path):
    b = open(path, 'rb').read(); a, z = struct.pack('<I', 5000000), struct.pack('<I', 0); assert a in b
    f = os.path.join(lost, os.path.basename(path)); open(f, 'wb').write(b.replace(a, z)); return isa.Code(f)
if lost: new = short(sys.argv[3]); live = short(mod+'/vj_hy41_step.hsaco'); old = {k: live for k in live.kd if 'hc_site' in k}; only = ['hc_site']
bad = total = 0; gain = 0.
print('simulator', card.version(), flush=True)
for (k, g, _), (count, p) in sorted(runs.items()):
    nk = 'vj_hy41_close_t' if 'hc_site' in k and not struct.unpack_from('<I', bytes.fromhex(p[8]), 140)[0] else k+'_t'
    if nk not in new.kd: nk = k+'_g'                              # form @gate1
    if nk not in new.kd or lost and k == nk or only and not any(o in k for o in only): continue
    gx, gy, block, ka = int(p[5]), int(p[6]), int(p[7]), bytes.fromhex(p[8]); us = []
    own = sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q', ka[:len(ka)//8*8])}-{None})
    for seed in range(seeds):
        rng = np.random.default_rng(seed); seg = {a: fill(rng, k, n, seed % 2) for a, n in own}
        if 'lin_qk' in k:                                       # sums of squares behind q_a
            qd = struct.unpack_from('<Q', ka, 16)[0]; a, n = owner(qd); v = seg[a][qd-a+4096:qd-a+4160].view(np.float32); v[:] = np.abs(v)*64+1
        if 'hc_site' in k: exchange(ka, seg, rng, int(seed == 3))
        if lost and seed != 3:                                  # one cell missing, one with the tag before, one torn; seed 2: nothing of both peers
            q = struct.unpack_from('<7Q2I', ka); peers = [c for c in range(3) if c != q[7]]
            for c in peers if seed == 2 else peers[seed % 2:][:1]:
                a, n = owner(q[3+c]); w = seg[a][q[3+c]-a:q[3+c]-a+16384].view(np.uint32).reshape(1024, 4)
                if seed == 2: w[:] = 0
                else: w[int(rng.integers(1024))] = 0; w[int(rng.integers(1024)), 3] -= 1 << 16; w[int(rng.integers(1024)), 1] ^= 4
        res = []
        for c, name in ((old[k], k), (new, nk)):
            m = {a: v.copy() for a, v in seg.items()}
            f = card.launch(c, name, ka, (gx*block, gy, 1), (block, 1, 1), list(m.items()), threads=1, dry=False); res.append((f['us'], m))
        if 'close' in nk:                                        # `out`: thrown away, the next site writes it again
            v = struct.unpack_from('<Q', ka, 128)[0]; a, n = owner(v); assert (res[1][1][a][v-a:v-a+12288] == seg[a][v-a:v-a+12288]).all(); res[1][1][a][v-a:v-a+12288] = res[0][1][a][v-a:v-a+12288]
        (a, o), (b, z) = res; same = all((o[q] == z[q]).all() for q in o); wrote = any((o[q] != seg[q]).any() for q in o); ok = same and (wrote or 'hc_site' in k and seed == 3); bad += not ok; total += 1; us.append((a, b))
        if lost: a, n = owner(struct.unpack_from('<Q', ka, 48)[0]); o = struct.unpack_from('<Q', ka, 48)[0]-a; print('   seed', seed, 'status', [int(m[a][o:o+4].view(np.uint32)[0]) for _, m in res], 'equal', same, flush=True)
        if not ok: print('   FAIL seed', seed, 'equal', same, 'wrote', wrote)
    a, b = np.mean(us, 0); gain += count*(a-b)
    print(f'{nk[8:]:18s} x{count:<3d} grid {gx:4d}: {a:6.2f} -> {b:6.2f} us, {count*(a-b):6.1f} us a step; {seeds} contents {"PASS" if ok else "FAIL"}', flush=True)
print(f'{total-bad} of {total} PASS, {gain:.0f} us a step'); sys.exit(bad != 0)
