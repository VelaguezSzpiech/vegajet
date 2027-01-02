#!/usr/bin/env python3
"""Simulate and BITS-EQUAL verify down_x64_2t (768 groups, 2 tiles x 64 cols/wave) vs vj_hy41_down_x64."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(42)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_X64 = '/srv/dev-bulk/builds/hy41/draft2/eng11/mod'
M_OUT = '/srv/dev-bulk/builds/hy41/decode3/down1/mod'
T = '/srv/dev-bulk/builds/hy41/decode3/down1/tr'

def perm_sg32_fdot2_vec(raw_u32):
    out = np.zeros_like(raw_u32)
    for k in range(16):
        out |= ((raw_u32 >> (2 * k)) & 1) << (15 - k)
        out |= ((raw_u32 >> (2 * k + 1)) & 1) << (31 - k)
    return out

def pack_down_x64_expert(raw_e, fmt):
    bb = {23: 136, 21: 110, 18: 98}[fmt]
    tb = 64 * bb
    dst = np.zeros((2, 24, tb), dtype=np.uint8)
    for b in range(2):
        for t in range(24):
            p = raw_e[t*64:(t+1)*64, b, :]
            d = dst[b, t]
            if fmt == 23:
                d[0:128] = p[:, 0:2].reshape(-1)
                d[128:256] = p[:, 2:4].reshape(-1)
                d[256:512] = p[:, 4:8].reshape(-1)
                q = p[:, 8:136].reshape(64, 8, 16)
                out_q = np.empty((8, 4, 64, 4), dtype=np.uint8)
                for j in range(16):
                    idx = 2 * (j & 7)
                    sh = 4 if (j & 8) else 0
                    val = ((q[:, :, idx] >> sh) & 15) | (((q[:, :, idx + 1] >> sh) & 15) << 4)
                    out_q[:, j >> 2, :, j & 3] = val.T
                d[512:] = out_q.reshape(-1)
            elif fmt == 21:
                d[0:128] = p[:, 0:2].reshape(-1)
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
                d[0:128] = p[:, 0:2].reshape(-1)
                for g in range(8):
                    gp = 128 + g * 768
                    d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
                    d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
                    d[gp+512:gp+768] = p[:, 66+g*4:70+g*4].reshape(-1)
    return dst.reshape(-1)

ids = np.sort(rng.choice(32, 16, replace=False)).astype(np.uint32)
wt = (rng.random(16) * 0.2 + 0.01).astype(np.float32)
act = (rng.standard_normal(16 * 512) * 0.5).astype(np.float32)
act[3 * 512 + 32 : 3 * 512 + 48] *= 1e-3

suffix = sys.argv[1] if len(sys.argv) > 1 else '2t'
fmts = [(23, 136, 23), (21, 110, 11), (18, 98, 7)]

base_step, cand_step = 0.0, 0.0
for fmt, bb, w_cnt in fmts:
    stride = 1536 * 2 * bb
    w_raw = rng.integers(0, 256, (32, 1536, 2, bb), dtype=np.uint8)
    d_vals = (rng.standard_normal((32, 1536, 2)) * 0.05).astype(np.float16).view(np.uint8).reshape(32, 1536, 2, 2)
    w_raw[:, :, :, 0:2] = d_vals
    w_x64 = np.zeros((32, stride), dtype=np.uint8)
    for e in ids:
        w_x64[e] = pack_down_x64_expert(w_raw[e], fmt)
    w_flat = w_x64.reshape(-1)

    part0 = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    sync0 = np.zeros(256, dtype=np.uint8)
    out0 = np.zeros(1536 * 4, dtype=np.uint8)
    ka = struct.pack('<7Q2I', S(1), S(2), S(3), S(4), S(5), S(6), S(7), stride, 0x58363444)
    mem0 = [(S(1), w_flat), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)),
            (S(4), act.view(np.uint8)), (S(5), part0), (S(6), sync0), (S(7), out0)]
    r0 = card.launch(isa.Code(f'{M_X64}/vj_hy41_down_x64_{fmt}.hsaco'), f'vj_hy41_down_x64_{fmt}',
                     ka, (768 * 128, 1, 1), (128, 1, 1), mem0, threads=4, dry=False)
    base_step += w_cnt * r0['us']

    part1 = np.zeros(24 * 64 * 64 * 4, dtype=np.uint8)
    sync1 = np.zeros(256, dtype=np.uint8)
    out1 = np.zeros(1536 * 4, dtype=np.uint8)
    mem1 = [(S(1), w_flat), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)),
            (S(4), act.view(np.uint8)), (S(5), part1), (S(6), sync1), (S(7), out1)]
    kname = f'vj_hy41_down_x64_{suffix}_{fmt}'
    tr_path = f'{T}/{suffix}_{fmt}.tr'
    r1 = card.launch(isa.Code(f'{M_OUT}/{kname}.hsaco'), kname,
                     ka, (768 * 128, 1, 1), (128, 1, 1), mem1, threads=4, dry=False, save=tr_path)
    cand_step += w_cnt * r1['us']

    diff = int(np.sum(out0.view(np.uint32) != out1.view(np.uint32)))
    snz = int(np.sum(sync1.view(np.uint32) != 0))
    nans = int(np.sum(~np.isfinite(out1.view(np.float32))))
    delta = (r1['us'] - r0['us']) / r0['us'] * 100.0
    print(f'REF  x64_{fmt}: us={r0["us"]:6.2f} alu={r0["alu"]/1e3:5.0f}k lds={r0["lds"]/1e3:5.1f}k dram={r0["dram_b"]/1e6:5.2f}MB l2={r0["l2_b"]/1e6:5.2f}MB l1={r0["l1_b"]/1e6:5.2f}MB smem={r0["stall_mem"]/1e6:4.2f}M slds={r0["stall_lds"]/1e6:4.2f}M')
    print(f'CAND {suffix}_{fmt} : us={r1["us"]:6.2f} ({delta:+5.1f}%) diff={diff}/1536 snz={snz} nan={nans} '
          f'alu={r1["alu"]/1e3:5.0f}k lds={r1["lds"]/1e3:5.1f}k dram={r1["dram_b"]/1e6:5.2f}MB l2={r1["l2_b"]/1e6:5.2f}MB l1={r1["l1_b"]/1e6:5.2f}MB smem={r1["stall_mem"]/1e6:4.2f}M slds={r1["stall_lds"]/1e6:4.2f}M\n', flush=True)

print(f'41-layer weighted: REF={base_step:.1f} -> CAND={cand_step:.1f} us/step (delta {cand_step-base_step:+.1f} us, {(cand_step-base_step)/base_step*100:+.1f}%)', flush=True)
