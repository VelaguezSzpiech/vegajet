#!/usr/bin/env python3
"""Test Idea 11 (Pre-signed 32 KB / 64 KB LDS grid tables) on IQ3_XXS (18) and IQ3_S (21)
against vj_hy41_down_sl_{18,21} for BITS EQUAL + timing!"""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(123)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_SL = '/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl'
M_PS = '/srv/dev-bulk/builds/hy41/decode3/down1/ps'
BB = {21: 110, 18: 98}

def perm_sg32_fdot2_vec(raw_u32):
    out = np.zeros_like(raw_u32)
    for k in range(16):
        out |= ((raw_u32 >> (2 * k)) & 1) << (15 - k)
        out |= ((raw_u32 >> (2 * k + 1)) & 1) << (31 - k)
    return out

def pack_down_expert(raw_e, fmt, perm_sg=True):
    bb = BB[fmt]
    tb = 64 * bb
    dst = np.zeros((2, 24, tb), dtype=np.uint8)
    for b in range(2):
        for t in range(24):
            p = raw_e[t*64:(t+1)*64, b, :]
            d = np.zeros(tb, dtype=np.uint8)
            d[0:128] = p[:, 0:2].reshape(-1)
            if fmt == 21:
                d[128:384] = p[:, 106:110].reshape(-1)
                d[384:640] = p[:, 66:70].reshape(-1)
                d[640:896] = p[:, 70:74].reshape(-1)
                for g in range(8):
                    gp = 896 + g * 768
                    d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
                    d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
                    sg = np.ascontiguousarray(p[:, 74+g*4:78+g*4]).view(np.uint32).reshape(64)
                    d[gp+512:gp+768] = (perm_sg32_fdot2_vec(sg) if perm_sg else sg).view(np.uint8)
            elif fmt == 18:
                for g in range(8):
                    gp = 128 + g * 768
                    d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
                    d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
                    d[gp+512:gp+768] = p[:, 66+g*4:70+g*4].reshape(-1)
            dst[b, t] = d
    return dst.reshape(-1)

ids = np.sort(rng.choice(20, 16, replace=False)).astype(np.uint32)
qa = np.zeros(36864, dtype=np.uint8)
qa_u32 = qa.view(np.uint32)
for q in range(64):
    qa_u32[q*144:q*144+64] = (rng.standard_normal(128) * 0.3).astype(np.float16).view(np.uint32)
    qa_u32[q*144+64:q*144+128] = (rng.standard_normal(128) * 0.05).astype(np.float16).view(np.uint32)
    qa_u32[q*144+128:q*144+136] = np.ones(8, dtype=np.float32).view(np.uint32)

for fmt, gx_ps, bs_ps in [(18, 120, 14*64), (21, 60, 13*64)]:
    stride = 2 * 24 * 64 * BB[fmt]
    w_raw = rng.integers(0, 256, (20, 1536, 2, BB[fmt]), dtype=np.uint8)
    w_raw[:, :, :, 0:2] = (rng.standard_normal((20, 1536, 2)) * 0.05).astype(np.float16).view(np.uint8).reshape(20, 1536, 2, 2)
    w_sl = np.zeros((20, stride), dtype=np.uint8)
    w_ps = np.zeros((20, stride), dtype=np.uint8)
    for e in ids:
        w_sl[e] = pack_down_expert(w_raw[e], fmt, perm_sg=True)
        w_ps[e] = pack_down_expert(w_raw[e], fmt, perm_sg=(fmt == 18))

    ka = struct.pack('<7Q2I', S(1), S(2), 0, S(4), S(5), S(6), S(7), stride, 0x534C3634)
    # REF sl768
    p0, s0, o0 = np.zeros(24*32*64*4, np.uint8), np.zeros(1536, np.uint8), np.zeros(1536*4, np.uint8)
    r0 = card.launch(isa.Code(f'{M_SL}/vj_hy41_down_sl_{fmt}.hsaco'), f'vj_hy41_down_sl_{fmt}', ka,
                     (768*128,1,1), (128,1,1), [(S(1),w_sl.reshape(-1)),(S(2),ids.view(np.uint8)),(S(4),qa),(S(5),p0),(S(6),s0),(S(7),o0)], threads=4, dry=False)
    # PS
    p1, s1, o1 = np.zeros(24*32*64*4, np.uint8), np.zeros(1536, np.uint8), np.zeros(1536*4, np.uint8)
    kn = f'vj_hy41_down_ps_{fmt}'
    r1 = card.launch(isa.Code(f'{M_PS}/{kn}.hsaco'), kn, ka,
                     (gx_ps*bs_ps,1,1), (bs_ps,1,1), [(S(1),w_ps.reshape(-1)),(S(2),ids.view(np.uint8)),(S(4),qa),(S(5),p1),(S(6),s1),(S(7),o1)], threads=4, dry=False)
    diff = int(np.sum(o0.view(np.uint32) != o1.view(np.uint32)))
    snz = int(np.sum(s1.view(np.uint32) != 0))
    nan = int(np.sum(~np.isfinite(o1.view(np.float32))))
    print(f'FMT={fmt}: REF sl768 us={r0["us"]:5.2f} alu={r0["alu"]/1e3:4.0f}k lds={r0["lds"]/1e3:5.1f}k l2={r0["l2_b"]/1e6:4.2f} start={r0["start_us"]:.2f}', flush=True)
    print(f'      PS  ({gx_ps:3d}x{bs_ps:3d}) us={r1["us"]:5.2f} ({(r1["us"]-r0["us"])/r0["us"]*100:+5.1f}%) diff={diff}/1536 snz={snz} nan={nan} '
          f'alu={r1["alu"]/1e3:4.0f}k lds={r1["lds"]/1e3:5.1f}k dram={r1["dram_b"]/1e6:4.2f} l2={r1["l2_b"]/1e6:4.2f} l1={r1["l1_b"]/1e6:4.2f} '
          f'start={r1["start_us"]:.2f} smem={r1["stall_mem"]/1e6:4.2f}M slds={r1["stall_lds"]/1e6:4.2f}M', flush=True)
