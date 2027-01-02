#!/usr/bin/env python3
"""End-to-end BITS EQUAL + timing verification of Idea 12:
  gu_sl_v2 (overlapped kTab+fetch0, tile-first tg, early wt, alias-free part, 64B sync)
  + down_sl_v5 (tile-first, 2-barrier separate m.over, alias-free part, hi_bit11 on 21)
  + optional ps_18 (120x896 32KB pre-signed IQ3_XXS)
vs baseline (gu_s64 -> down_x64) AND previous (gu_s64_sl -> down_sl 383b7d0f) across all 7 model format pairs!"""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(123)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_SL = '/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl'
M_V2 = '/srv/dev-bulk/builds/hy41/decode3/down1/v2'
M_PS = '/srv/dev-bulk/builds/hy41/decode3/down1/ps'
BB = {23: 136, 21: 110, 18: 98, 22: 82, 16: 66}

def perm_sg32_fdot2_vec(raw_u32):
    out = np.zeros_like(raw_u32)
    for k in range(16):
        out |= ((raw_u32 >> (2 * k)) & 1) << (15 - k)
        out |= ((raw_u32 >> (2 * k + 1)) & 1) << (31 - k)
    return out

def pack_gu_row64_tile(p, fmt):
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
wt[3] = np.float32(1e-3)
u_vec = (rng.standard_normal(1536) * 0.5).astype(np.float32)

tot = {k: 0.0 for k in ('gu_v1', 'gu_v2', 'dn_v1', 'dn_v5', 'dn_v5_384', 'dn_v5_ps18')}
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

    # V1 (383b7d0f): gu_s64_sl -> down_sl
    gp1, gs1, qa1 = np.zeros(6*16*1024*4, np.uint8), np.zeros(1024, np.uint8), np.zeros(36864, np.uint8)
    ka_gu = struct.pack('<6QIf4I2Q', S(1), S(2), S(3), S(4), 0, S(6), gu_stride, 7.0, 6, 1, 0x4755534C, 0, S(7), S(8))
    r_gu1 = card.launch(isa.Code(f'{M_SL}/vj_hy41_gu_s64_sl_{gu_tag}.hsaco'), f'vj_hy41_gu_s64_sl_{gu_tag}', ka_gu,
                        (768*128,1,1), (128,1,1), [(S(1),w_gu_f),(S(2),ids.view(np.uint8)),(S(3),u_vec.view(np.uint8)),(S(4),gp1),(S(6),gs1),(S(7),wt.view(np.uint8)),(S(8),qa1)], threads=4, dry=False)
    dp1, ds1, o1 = np.zeros(24*32*64*4, np.uint8), np.zeros(1536, np.uint8), np.zeros(1536*4, np.uint8)
    ka_dn = struct.pack('<7Q2I', S(1), S(2), 0, S(4), S(5), S(6), S(7), dn_stride, 0x534C3634)
    r_dn1 = card.launch(isa.Code(f'{M_SL}/vj_hy41_down_sl_{df}.hsaco'), f'vj_hy41_down_sl_{df}', ka_dn,
                        (768*128,1,1), (128,1,1), [(S(1),w_dn_f),(S(2),ids.view(np.uint8)),(S(4),qa1),(S(5),dp1),(S(6),ds1),(S(7),o1)], threads=4, dry=False)

    # V2: gu_sl_v2 -> down_v5 (768, 384, and ps18 for df==18)
    gp2, gs2, qa2 = np.zeros(6*(16*1024+64)*4, np.uint8), np.zeros(128*64, np.uint8), np.zeros(36864, np.uint8)
    r_gu2 = card.launch(isa.Code(f'{M_V2}/vj_hy41_gu_v2_sl_{gu_tag}.hsaco'), f'vj_hy41_gu_v2_sl_{gu_tag}', ka_gu,
                        (768*128,1,1), (128,1,1), [(S(1),w_gu_f),(S(2),ids.view(np.uint8)),(S(3),u_vec.view(np.uint8)),(S(4),gp2),(S(6),gs2),(S(7),wt.view(np.uint8)),(S(8),qa2)], threads=4, dry=False)
    qdiff = int(np.sum(qa1 != qa2))
    gsnz2 = int(np.sum(gs2.view(np.uint32) != 0))

    dp2, ds2, o2 = np.zeros(24*33*64*4, np.uint8), np.zeros(1536, np.uint8), np.zeros(1536*4, np.uint8)
    r_dn2 = card.launch(isa.Code(f'{M_V2}/vj_hy41_down_v5_{df}.hsaco'), f'vj_hy41_down_v5_{df}', ka_dn,
                        (768*128,1,1), (128,1,1), [(S(1),w_dn_f),(S(2),ids.view(np.uint8)),(S(4),qa2),(S(5),dp2),(S(6),ds2),(S(7),o2)], threads=4, dry=False)
    d2 = int(np.sum(o1.view(np.uint32) != o2.view(np.uint32)))
    snz2 = int(np.sum(ds2.view(np.uint32) != 0))

    dp3, ds3, o3 = np.zeros(24*25*64*4, np.uint8), np.zeros(1536, np.uint8), np.zeros(1536*4, np.uint8)
    r_dn3 = card.launch(isa.Code(f'{M_V2}/vj_hy41_down_v5_384_{df}.hsaco'), f'vj_hy41_down_v5_384_{df}', ka_dn,
                        (384*256,1,1), (256,1,1), [(S(1),w_dn_f),(S(2),ids.view(np.uint8)),(S(4),qa2),(S(5),dp3),(S(6),ds3),(S(7),o3)], threads=4, dry=False)
    d3 = int(np.sum(o1.view(np.uint32) != o3.view(np.uint32)))
    snz3 = int(np.sum(ds3.view(np.uint32) != 0))

    ps_u = r_dn2['us']
    ps_s = ''
    if df == 18:
        dp4, ds4, o4 = np.zeros(24*32*64*4, np.uint8), np.zeros(1536, np.uint8), np.zeros(1536*4, np.uint8)
        r_ps = card.launch(isa.Code(f'{M_PS}/vj_hy41_down_ps_18.hsaco'), 'vj_hy41_down_ps_18', ka_dn,
                           (120*896,1,1), (896,1,1), [(S(1),w_dn_f),(S(2),ids.view(np.uint8)),(S(4),qa2),(S(5),dp4),(S(6),ds4),(S(7),o4)], threads=4, dry=False)
        d4 = int(np.sum(o1.view(np.uint32) != o4.view(np.uint32)))
        ps_u = r_ps['us']
        ps_s = f' | ps18 {ps_u:5.2f} diff={d4}'
        if d4: all_ok = False

    if qdiff or gsnz2 or d2 or snz2 or d3 or snz3: all_ok = False
    tot['gu_v1'] += layers * r_gu1['us']
    tot['gu_v2'] += layers * r_gu2['us']
    tot['dn_v1'] += layers * r_dn1['us']
    tot['dn_v5'] += layers * r_dn2['us']
    tot['dn_v5_384'] += layers * r_dn3['us']
    tot['dn_v5_ps18'] += layers * ps_u
    print(f'({gf:2d},{uf:2d}->{df:2d} x{layers:2d}): '
          f'gu {r_gu1["us"]:5.2f}->{r_gu2["us"]:5.2f} ({r_gu2["us"]-r_gu1["us"]:+.2f}) qd={qdiff} | '
          f'dn768 {r_dn1["us"]:5.2f}->{r_dn2["us"]:5.2f} ({r_dn2["us"]-r_dn1["us"]:+.2f}) d={d2} | '
          f'dn384 {r_dn3["us"]:5.2f} d={d3}{ps_s} | snz={gsnz2}/{snz2}/{snz3}', flush=True)

print('\n41-LAYER WEIGHTED END-TO-END (SIMULATED):')
print(f'  gu_sl:      {tot["gu_v1"]:6.1f} -> {tot["gu_v2"]:6.1f} us/step (delta {tot["gu_v2"]-tot["gu_v1"]:+.1f} us)')
print(f'  down768:    {tot["dn_v1"]:6.1f} -> {tot["dn_v5"]:6.1f} us/step (delta {tot["dn_v5"]-tot["dn_v1"]:+.1f} us)')
print(f'  down768+ps: {tot["dn_v1"]:6.1f} -> {tot["dn_v5_ps18"]:6.1f} us/step (delta {tot["dn_v5_ps18"]-tot["dn_v1"]:+.1f} us)')
print(f'  down384:    {tot["dn_v1"]:6.1f} -> {tot["dn_v5_384"]:6.1f} us/step (delta {tot["dn_v5_384"]-tot["dn_v1"]:+.1f} us)')
print(f'  COMBINED (gu_v2+dn_v5):      {tot["gu_v1"]+tot["dn_v1"]:6.1f} -> {tot["gu_v2"]+tot["dn_v5"]:6.1f} us/step (NET {tot["gu_v2"]+tot["dn_v5"]-tot["gu_v1"]-tot["dn_v1"]:+.1f} us vs 383b7d0f!)')
print(f'  COMBINED (gu_v2+dn_v5+ps18): {tot["gu_v1"]+tot["dn_v1"]:6.1f} -> {tot["gu_v2"]+tot["dn_v5_ps18"]:6.1f} us/step (NET {tot["gu_v2"]+tot["dn_v5_ps18"]-tot["gu_v1"]-tot["dn_v1"]:+.1f} us vs 383b7d0f!)')
print(f'OVERALL BITS EQUAL: {"PASS" if all_ok else "FAIL"}', flush=True)
sys.exit(0 if all_ok else 1)
