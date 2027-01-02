#!/usr/bin/env python3
"""End-to-end BITS EQUAL + timing verification: (gu_s64_sl -> down_sl / down_sl384) vs (gu_s64 -> down_x64)
across all 6 Gate/Up format pairs and all 3 Down formats."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(123)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_REF_GU = '/srv/dev-bulk/builds/hy41/draft2/eng11/mod'
M_REF_DN = '/srv/dev-bulk/builds/hy41/draft2/eng11/mod'
M_SL     = '/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl'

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

# All 7 real model (gf, uf, df, layer_count) pairs!
pairs = [
    (23, 23, 23, 12, '23'),
    (21, 21, 23, 11, '21'),
    (18, 18, 21,  3, '18'),
    (22, 18, 21,  1, '22_18'),
    (22, 22, 21,  7, '22'),
    (22, 22, 18,  2, '22'),
    (16, 16, 18,  5, '16'),
]

ids = np.sort(rng.choice(20, 16, replace=False)).astype(np.uint32)
wt = (rng.random(16) * 0.2 + 0.01).astype(np.float32)
wt[3] = np.float32(1e-3)  # Force small < 0.5 boost path in halves!
u_vec = (rng.standard_normal(1536) * 0.5).astype(np.float32)

tot_gu_ref, tot_gu_sl, tot_dn_ref, tot_dn_sl, tot_dn_384 = 0.0, 0.0, 0.0, 0.0, 0.0
all_ok = True

for gf, uf, df, layers, gu_tag in pairs:
    gu_stride = 6 * (512 * BB[gf] + 512 * BB[uf])
    dn_stride = 2 * 24 * 64 * BB[df]

    w_gu = np.zeros((20, gu_stride), dtype=np.uint8)
    w_dn = np.zeros((20, dn_stride), dtype=np.uint8)
    for e in ids:
        rg = rng.integers(0, 256, (512, 6, BB[gf]), dtype=np.uint8)
        ru = rng.integers(0, 256, (512, 6, BB[uf]), dtype=np.uint8)
        rd = rng.integers(0, 256, (1536, 2, BB[df]), dtype=np.uint8)
        rg[:, :, 0:2] = (rng.standard_normal((512, 6)) * 0.05).astype(np.float16).view(np.uint8).reshape(512, 6, 2)
        ru[:, :, 0:2] = (rng.standard_normal((512, 6)) * 0.05).astype(np.float16).view(np.uint8).reshape(512, 6, 2)
        rd[:, :, 0:2] = (rng.standard_normal((1536, 2)) * 0.05).astype(np.float16).view(np.uint8).reshape(1536, 2, 2)
        w_gu[e] = pack_gu_expert(rg, ru, gf, uf)
        w_dn[e] = pack_down_expert(rd, df)
    w_gu_f, w_dn_f = w_gu.reshape(-1), w_dn.reshape(-1)

    # --- ARM 0: REF gu_s64 -> REF down_x64 ---
    gu_part0 = np.zeros(6 * 16 * 1024 * 4, dtype=np.uint8)
    gu_sync0 = np.zeros(1024, dtype=np.uint8)
    act0     = np.zeros(16 * 512 * 4, dtype=np.uint8)
    ka_gu0   = struct.pack('<6QIf3I', S(1), S(2), S(3), S(4), S(5), S(6), gu_stride, 7.0, 6, 1, 0x47554C55)
    mem_gu0  = [(S(1), w_gu_f), (S(2), ids.view(np.uint8)), (S(3), u_vec.view(np.uint8)),
                (S(4), gu_part0), (S(5), act0), (S(6), gu_sync0)]
    gu_k0    = f'vj_hy41_gu_s64_{gu_tag}'
    r_gu0    = card.launch(isa.Code(f'{M_REF_GU}/{gu_k0}.hsaco'), gu_k0, ka_gu0, (768*128,1,1), (128,1,1), mem_gu0, threads=4, dry=False)

    dn_part0 = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    dn_sync0 = np.zeros(256, dtype=np.uint8)
    out0     = np.zeros(1536 * 4, dtype=np.uint8)
    ka_dn0   = struct.pack('<7Q2I', S(1), S(2), S(3), S(4), S(5), S(6), S(7), dn_stride, 0x58363444)
    mem_dn0  = [(S(1), w_dn_f), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)),
                (S(4), act0), (S(5), dn_part0), (S(6), dn_sync0), (S(7), out0)]
    dn_k0    = f'vj_hy41_down_x64_{df}'
    r_dn0    = card.launch(isa.Code(f'{M_REF_DN}/{dn_k0}.hsaco'), dn_k0, ka_dn0, (768*128,1,1), (128,1,1), mem_dn0, threads=4, dry=False)

    # --- ARM 1: OUR gu_s64_sl -> OUR down_sl (G=768) & down_sl384 (G=384) ---
    gu_part1 = np.zeros(6 * 16 * 1024 * 4, dtype=np.uint8)
    gu_sync1 = np.zeros(1024, dtype=np.uint8)
    qa1      = np.zeros(36864, dtype=np.uint8)
    ka_gu1   = struct.pack('<6QIf4I2Q', S(1), S(2), S(3), S(4), 0, S(6), gu_stride, 7.0, 6, 1, 0x4755534C, 0, S(7), S(8))
    mem_gu1  = [(S(1), w_gu_f), (S(2), ids.view(np.uint8)), (S(3), u_vec.view(np.uint8)),
                (S(4), gu_part1), (S(6), gu_sync1), (S(7), wt.view(np.uint8)), (S(8), qa1)]
    gu_k1    = f'vj_hy41_gu_s64_sl_{gu_tag}'
    r_gu1    = card.launch(isa.Code(f'{M_SL}/{gu_k1}.hsaco'), gu_k1, ka_gu1, (768*128,1,1), (128,1,1), mem_gu1, threads=4, dry=False)
    gu_snz   = int(np.sum(gu_sync1.view(np.uint32) != 0))

    # G=768
    dn_part1 = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    dn_sync1 = np.zeros(1536, dtype=np.uint8)
    out1     = np.zeros(1536 * 4, dtype=np.uint8)
    ka_dn1   = struct.pack('<7Q2I', S(1), S(2), 0, S(4), S(5), S(6), S(7), dn_stride, 0x534C3634)
    mem_dn1  = [(S(1), w_dn_f), (S(2), ids.view(np.uint8)), (S(4), qa1),
                (S(5), dn_part1), (S(6), dn_sync1), (S(7), out1)]
    dn_k1    = f'vj_hy41_down_sl_{df}'
    r_dn1    = card.launch(isa.Code(f'{M_SL}/{dn_k1}.hsaco'), dn_k1, ka_dn1, (768*128,1,1), (128,1,1), mem_dn1, threads=4, dry=False)
    diff1    = int(np.sum(out0.view(np.uint32) != out1.view(np.uint32)))
    snz1     = int(np.sum(dn_sync1.view(np.uint32) != 0))
    nan1     = int(np.sum(~np.isfinite(out1.view(np.float32))))

    # G=384
    dn_part2 = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    dn_sync2 = np.zeros(1536, dtype=np.uint8)
    out2     = np.zeros(1536 * 4, dtype=np.uint8)
    mem_dn2  = [(S(1), w_dn_f), (S(2), ids.view(np.uint8)), (S(4), qa1),
                (S(5), dn_part2), (S(6), dn_sync2), (S(7), out2)]
    dn_k2    = f'vj_hy41_down_sl384_{df}'
    r_dn2    = card.launch(isa.Code(f'{M_SL}/{dn_k2}.hsaco'), dn_k2, ka_dn1, (384*256,1,1), (256,1,1), mem_dn2, threads=4, dry=False)
    diff2    = int(np.sum(out0.view(np.uint32) != out2.view(np.uint32)))
    snz2     = int(np.sum(dn_sync2.view(np.uint32) != 0))
    nan2     = int(np.sum(~np.isfinite(out2.view(np.float32))))

    if diff1 or diff2 or gu_snz or snz1 or snz2 or nan1 or nan2:
        all_ok = False
    tot_gu_ref += layers * r_gu0['us']
    tot_gu_sl  += layers * r_gu1['us']
    tot_dn_ref += layers * r_dn0['us']
    tot_dn_sl  += layers * r_dn1['us']
    tot_dn_384 += layers * r_dn2['us']

    print(f'({gf:2d},{uf:2d}->{df:2d} x{layers:2d}): '
          f'gu {r_gu0["us"]:5.2f}->{r_gu1["us"]:5.2f} ({r_gu1["us"]-r_gu0["us"]:+.2f}) | '
          f'dn768 {r_dn0["us"]:5.2f}->{r_dn1["us"]:5.2f} ({r_dn1["us"]-r_dn0["us"]:+.2f}) diff={diff1}/1536 | '
          f'dn384 {r_dn2["us"]:5.2f} ({r_dn2["us"]-r_dn0["us"]:+.2f}) diff={diff2}/1536 | '
          f'snz={gu_snz}/{snz1}/{snz2} nan={nan1}/{nan2}', flush=True)

print(f'\n41-LAYER WEIGHTED END-TO-END (SIMULATED):')
print(f'  gu_s64:   {tot_gu_ref:6.1f} -> {tot_gu_sl:6.1f} us/step (delta {tot_gu_sl - tot_gu_ref:+.1f} us)')
print(f'  down768:  {tot_dn_ref:6.1f} -> {tot_dn_sl:6.1f} us/step (delta {tot_dn_sl - tot_dn_ref:+.1f} us)')
print(f'  down384:  {tot_dn_ref:6.1f} -> {tot_dn_384:6.1f} us/step (delta {tot_dn_384 - tot_dn_ref:+.1f} us)')
print(f'  COMBINED (gu+dn768): {tot_gu_ref+tot_dn_ref:6.1f} -> {tot_gu_sl+tot_dn_sl:6.1f} us/step (NET {tot_gu_sl+tot_dn_sl-tot_gu_ref-tot_dn_ref:+.1f} us vs gu64+down64)')
print(f'  COMBINED (gu+dn384): {tot_gu_ref+tot_dn_ref:6.1f} -> {tot_gu_sl+tot_dn_384:6.1f} us/step (NET {tot_gu_sl+tot_dn_384-tot_gu_ref-tot_dn_ref:+.1f} us vs gu64+down64)')
print(f'OVERALL BITS EQUAL + ZERO SYNC + ZERO NAN: {"PASS" if all_ok else "FAIL"}', flush=True)
sys.exit(0 if all_ok else 1)
