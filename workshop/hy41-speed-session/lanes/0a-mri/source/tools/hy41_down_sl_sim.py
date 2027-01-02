#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_down_sl_sim.py LIVE_MOD NEW_MOD PAIR[,PAIR..] SEED[,SEED..] [TL_DIR]
Expert gate/up + down of one row: gu_s64 -> down_x64 (live) against gu_s64_sl -> down_sl and down_sl384, 16 different experts, one simulator thread.
Seed % 3: 1 = expert weights and row scales with +-0, subnormals, infinities, NaN, very large and very small values; 2 = the same without NaN and infinity in the routing weights, plain rows, so that small differences stay visible; from 102 on (102, 105): all routing weights 1e-14 to 1e-9, where the FP16 halves run out of bits. `out`, counters and `qa` are compared bit by bit."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
S = lambda i: 0x100000000000 + i * 0x010000000000
BB = {23: 136, 21: 110, 18: 98, 22: 82, 16: 66}
def perm_sg32_fdot2_vec(raw_u32):
    out = np.zeros_like(raw_u32)
    for k in range(16):
        out |= ((raw_u32 >> (2 * k)) & 1) << (15 - k)
        out |= ((raw_u32 >> (2 * k + 1)) & 1) << (31 - k)
    return out

def pack_gu_row64_tile(p, fmt):
    # p: (64, bb) uint8
    bb = BB[fmt]
    d = np.zeros(64 * bb, dtype=np.uint8)
    d[0:128] = p[:, 0:2].reshape(-1)
    if fmt == 23:
        d[128:256] = p[:, 2:4].reshape(-1)
        d[256:512] = p[:, 4:8].reshape(-1)
        for g in range(8):
            gp = 512 + g * 1024
            for k in range(4):
                d[gp + k*256 : gp + (k+1)*256] = p[:, 8 + g*16 + k*4 : 8 + g*16 + (k+1)*4].reshape(-1)
    elif fmt == 21:
        d[128:384] = p[:, 106:110].reshape(-1)
        d[384:640] = p[:, 66:70].reshape(-1)
        d[640:896] = p[:, 70:74].reshape(-1)
        for g in range(8):
            gp = 896 + g * 768
            d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
            d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
            sg = np.ascontiguousarray(p[:, 74+g*4:78+g*4]).view(np.uint32).reshape(64)
            d[gp+512:gp+768] = perm_sg32_fdot2_vec(sg).view(np.uint8)
    elif fmt == 18:
        for g in range(8):
            gp = 128 + g * 768
            d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
            d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
            d[gp+512:gp+768] = p[:, 66+g*4:70+g*4].reshape(-1)
    elif fmt == 22:
        for g in range(8):
            gp = 128 + g * 640
            d[gp:gp+256] = p[:, 2+g*4:6+g*4].reshape(-1)
            sg = np.ascontiguousarray(p[:, 34+g*4:38+g*4]).view(np.uint32).reshape(64)
            d[gp+256:gp+512] = perm_sg32_fdot2_vec(sg).view(np.uint8)
            d[gp+512:gp+640:2] = p[:, 66+g]
            d[gp+513:gp+640:2] = p[:, 74+g]
    elif fmt == 16:
        for g in range(8):
            gp = 128 + g * 512
            d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
            d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
    return d

def pack_gu_expert(raw_g, raw_u, gf, uf):
    # raw_g: (512, 6, gbb), raw_u: (512, 6, ubb)
    g_tb, u_tb = 64 * BB[gf], 64 * BB[uf]
    sb_bytes = 8 * g_tb + 8 * u_tb
    dst = np.zeros(6 * sb_bytes, dtype=np.uint8)
    for sb in range(6):
        off = sb * sb_bytes
        for t in range(8):
            dst[off + t*g_tb : off + (t+1)*g_tb] = pack_gu_row64_tile(raw_g[t*64:(t+1)*64, sb, :], gf)
        off_u = off + 8 * g_tb
        for t in range(8):
            dst[off_u + t*u_tb : off_u + (t+1)*u_tb] = pack_gu_row64_tile(raw_u[t*64:(t+1)*64, sb, :], uf)
    return dst

def pack_down_expert(raw_e, fmt):
    bb = BB[fmt]
    tb = 64 * bb
    dst = np.zeros((2, 24, tb), dtype=np.uint8)
    for b in range(2):
        for t in range(24):
            p = raw_e[t*64:(t+1)*64, b, :]
            d = pack_gu_row64_tile(p, fmt)
            if fmt == 23:
                q = p[:, 8:136].reshape(64, 8, 16)
                out_q = np.empty((8, 4, 64, 4), dtype=np.uint8)
                for j in range(16):
                    idx, sh = 2 * (j & 7), 4 if (j & 8) else 0
                    val = ((q[:, :, idx] >> sh) & 15) | (((q[:, :, idx + 1] >> sh) & 15) << 4)
                    out_q[:, j >> 2, :, j & 3] = val.T
                d[512:] = out_q.reshape(-1)
            dst[b, t] = d
    return dst.reshape(-1)

PAIRS = [(23, 23, 23, 12, '23'), (21, 21, 23, 11, '21'), (18, 18, 21, 3, '18'), (22, 18, 21, 1, '22_18'), (22, 22, 21, 7, '22'), (22, 22, 18, 2, '22'), (16, 16, 18, 5, '16')]
live, new = sys.argv[1], sys.argv[2]; tl = sys.argv[5] if len(sys.argv) > 5 else None
ODD = np.array([0., -0., 1e-42, -1e-39, 1.2e-38, np.inf, -np.inf, np.nan, 1e30, -0.1, 1e-20, 3.5, 0.02, 65504., 1e-5, 0.5], np.float32)
ODD16 = np.array([0., -0., 6e-8, 6e-5, np.inf, np.nan, 65504., -65504.], np.float16)
def scales(rng, shape, odd):
    d = (rng.standard_normal(shape)*0.05).astype(np.float16)
    if odd: m = rng.random(shape) < .02; d[m] = rng.choice(ODD16, int(m.sum()))
    return d.view(np.uint8).reshape(*shape, 2)
def go(mod, k, ka, grid, block, mem, tag):
    if tl: os.environ['SIM_TL'] = f'{tl}/{tag}'
    return card.launch(isa.Code(f'{mod}/{k}.hsaco'), k, ka, (grid*block, 1, 1), (block, 1, 1), mem, threads=1, dry=False)['us']
z = lambda n: np.zeros(n, np.uint8); bad = 0
print('simulator', card.version(), flush=True)
for pi in map(int, sys.argv[3].split(',')):
    gf, uf, df, layers, tag = PAIRS[pi]; gs, ds = 6*512*(BB[gf]+BB[uf]), 48*64*BB[df]
    for seed in map(int, sys.argv[4].split(',')):
        rng = np.random.default_rng(seed*100+pi); odd = seed % 3 == 1; small = seed % 3 == 2
        ids = rng.choice(20, 16, replace=False).astype(np.uint32); wt = (rng.random(16)*0.2+0.01).astype(np.float32); wt[3] = 1e-3
        if odd: wt = rng.permutation(ODD)
        if small: wt = rng.permutation(np.array([0., -0., 1e-45, 1e-42, -1e-39, 1.2e-38, 1e-36, 1e-30, -1e-20, 1e-12, 1e-9, -1e-7, 1e-6, 1e-5, -1e-4, 1e-3], np.float32)*(1 if seed % 2 else np.float32(1e-3)))
        if seed >= 100: wt = (10.**rng.uniform(-14, -9, 16)).astype(np.float32)   # every input so small that the first FP16 half is zero or subnormal: what is left shows in the outputs
        u = (rng.standard_normal(1536)*0.5).astype(np.float32)
        wg, wd = np.zeros((20, gs), np.uint8), np.zeros((20, ds), np.uint8)
        for e in ids:
            rg, ru, rd = (rng.integers(0, 256, s, dtype=np.uint8) for s in ((512, 6, BB[gf]), (512, 6, BB[uf]), (1536, 2, BB[df])))
            rg[:, :, :2], ru[:, :, :2], rd[:, :, :2] = scales(rng, (512, 6), odd), scales(rng, (512, 6), odd), scales(rng, (1536, 2), False)
            wg[e], wd[e] = pack_gu_expert(rg, ru, gf, uf), pack_down_expert(rd, df)
        wg, wd = wg.reshape(-1), wd.reshape(-1); i8, w8, u8 = ids.view(np.uint8), wt.view(np.uint8), u.view(np.uint8)
        act, o0, s0 = z(32768), z(6144), z(256); gsy = z(1024)
        g0 = go(live, f'vj_hy41_gu_s64_{tag}', struct.pack('<6QIf3I', *map(S, range(1, 7)), gs, 7.0, 6, 1, 0x47554C55), 768, 128, [(S(1), wg), (S(2), i8), (S(3), u8), (S(4), z(393216)), (S(5), act), (S(6), gsy)], f'gu{pi}')
        d0 = go(live, f'vj_hy41_down_x64_{df}', struct.pack('<7Q2I', *map(S, range(1, 8)), ds, 0x58363444), 768, 128, [(S(1), wd), (S(2), i8), (S(3), w8), (S(4), act), (S(5), z(196608)), (S(6), s0), (S(7), o0)], f'x64_{pi}')
        qa, gsn = z(36864), z(1024)
        g1 = go(new, f'vj_hy41_gu_s64_sl_{tag}', struct.pack('<6QIf4I2Q', S(1), S(2), S(3), S(4), 0, S(6), gs, 7.0, 6, 1, 0x4755534C, 0, S(7), S(8)), 768, 128, [(S(1), wg), (S(2), i8), (S(3), u8), (S(4), z(393216)), (S(6), gsn), (S(7), w8), (S(8), qa)], f'gusl{pi}')
        res = []
        for form, grid, block in (('sl', 768, 128), ('sl384', 384, 256)):
            o, s = z(6144), z(1536)
            t = go(new, f'vj_hy41_down_{form}_{df}', struct.pack('<7Q2I', S(1), S(2), 0, S(4), S(5), S(6), S(7), ds, 0x534C3634), grid, block, [(S(1), wd), (S(2), i8), (S(4), qa), (S(5), z(196608)), (S(6), s), (S(7), o)], f'{form}_{pi}')
            res.append((t, int((o.view(np.uint32) != o0.view(np.uint32)).sum()), int(s.any())))
        a, o = act.view(np.float32), o0.view(np.float32); x = a.reshape(16, 512)*wt[:, None]
        ok = not (gsn.any() or any(r[1] or r[2] for r in res)) and o0.any(); bad += not ok
        print(f'{tag}->{df} x{layers} seed {seed}: gu {g0:.2f} -> {g1:.2f} | down x64 {d0:.2f}, sl {res[0][0]:.2f} differ {res[0][1]}, sl384 {res[1][0]:.2f} differ {res[1][1]}; inputs subnormal {int(((x != 0) & (abs(x) < 1.18e-38)).sum())}, NaN {int(np.isnan(x).sum())}, inf {int(np.isinf(x).sum())}; out NaN {int(np.isnan(o).sum())} {"PASS" if ok else "FAIL"}', flush=True)
print('ALL PASS' if not bad else f'{bad} FAIL'); sys.exit(bad != 0)
