#!/usr/bin/env python3
"""Simulate and BITS-EQUAL verify down_x64_m (M=2,3,4) vs split's vj_hy41_down_x64_{23,21,18}."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(42)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_X64 = '/srv/dev-bulk/builds/hy41/draft2/eng11/mod'
M_OUT = '/srv/dev-bulk/builds/hy41/decode3/down1/mod'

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

ms = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [2, 3, 4]
fmts = [(23, 136, 23), (21, 110, 11), (18, 98, 7)]

ref_out = {}
ref_us = {}
w_packed = {}

for fmt, bb, _ in fmts:
    stride = 1536 * 2 * bb
    w_raw = rng.integers(0, 256, (32, 1536, 2, bb), dtype=np.uint8)
    d_vals = (rng.standard_normal((32, 1536, 2)) * 0.05).astype(np.float16).view(np.uint8).reshape(32, 1536, 2, 2)
    w_raw[:, :, :, 0:2] = d_vals
    w_x64 = np.zeros((32, stride), dtype=np.uint8)
    for e in ids:
        w_x64[e] = pack_down_x64_expert(w_raw[e], fmt)
    w_packed[fmt] = (w_x64.reshape(-1), stride)

    part = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    sync = np.zeros(256, dtype=np.uint8)
    out = np.zeros(1536 * 4, dtype=np.uint8)
    ka = struct.pack('<7Q2I', S(1), S(2), S(3), S(4), S(5), S(6), S(7), stride, 0x58363444)
    mem = [(S(1), w_packed[fmt][0]), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)),
           (S(4), act.view(np.uint8)), (S(5), part), (S(6), sync), (S(7), out)]
    r = card.launch(isa.Code(f'{M_X64}/vj_hy41_down_x64_{fmt}.hsaco'), f'vj_hy41_down_x64_{fmt}',
                    ka, (768 * 128, 1, 1), (128, 1, 1), mem, threads=4, dry=False)
    ref_out[fmt] = out.copy()
    ref_us[fmt] = r['us']
    print(f'REF  x64_{fmt}: us={r["us"]:6.2f} alu={r["alu"]/1e3:5.0f}k lds={r["lds"]/1e3:5.1f}k '
          f'dram={r["dram_b"]/1e6:5.2f}MB l2={r["l2_b"]/1e6:5.2f}MB l1={r["l1_b"]/1e6:5.2f}MB '
          f'start={r["start_us"]:.2f} smem={r["stall_mem"]/1e6:4.2f}M slds={r["stall_lds"]/1e6:4.2f}M', flush=True)

base_step = sum(w * ref_us[f] for f, _, w in fmts)
print(f'REF  41-layer weighted: {base_step:.1f} us/step\n', flush=True)

for M in ms:
    gx = 768 // M
    step = 0.0
    for fmt, bb, w_cnt in fmts:
        w_buf, stride = w_packed[fmt]
        part = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
        sync = np.zeros(256, dtype=np.uint8)
        out = np.zeros(1536 * 4, dtype=np.uint8)
        ka = struct.pack('<7Q2I', S(1), S(2), S(3), S(4), S(5), S(6), S(7), stride, 0x58363444)
        mem = [(S(1), w_buf), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)),
               (S(4), act.view(np.uint8)), (S(5), part), (S(6), sync), (S(7), out)]
        kname = f'vj_hy41_down_x64_m{M}_{fmt}'
        r = card.launch(isa.Code(f'{M_OUT}/{kname}.hsaco'), kname,
                        ka, (gx * 128, 1, 1), (128, 1, 1), mem, threads=4, dry=False)
        diff = int(np.sum(ref_out[fmt].view(np.uint32) != out.view(np.uint32)))
        snz = int(np.sum(sync.view(np.uint32) != 0))
        nans = int(np.sum(~np.isfinite(out.view(np.float32))))
        delta = (r['us'] - ref_us[fmt]) / ref_us[fmt] * 100.0
        step += w_cnt * r['us']
        print(f'M={M}  {kname:22s}: us={r["us"]:6.2f} ({delta:+5.1f}%) diff={diff}/1536 snz={snz} nan={nans} '
              f'alu={r["alu"]/1e3:5.0f}k lds={r["lds"]/1e3:5.1f}k dram={r["dram_b"]/1e6:5.2f}MB '
              f'l2={r["l2_b"]/1e6:5.2f}MB l1={r["l1_b"]/1e6:5.2f}MB start={r["start_us"]:.2f} '
              f'smem={r["stall_mem"]/1e6:4.2f}M slds={r["stall_lds"]/1e6:4.2f}M', flush=True)
    print(f'M={M}  41-layer weighted: {step:.1f} us/step (delta {step-base_step:+.1f} us, {(step-base_step)/base_step*100:+.1f}%)\n', flush=True)
