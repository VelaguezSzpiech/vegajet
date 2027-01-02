#!/usr/bin/env python3
"""Test v4 modes 1 (32-entry conflict-free LDS), 2 (hybrid 32+256), 3 (tile-first) on IQ4_XS."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(123)
S = lambda i: 0x100000000000 + i * 0x010000000000
M_SL = '/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl'
M_V4 = '/srv/dev-bulk/builds/hy41/decode3/down1/v4'

stride = 2 * 24 * 64 * 136
ids = np.sort(rng.choice(20, 16, replace=False)).astype(np.uint32)
w_dn = rng.integers(0, 256, (20, stride), dtype=np.uint8)
for e in ids:
    for b in range(2):
        for t in range(24):
            off = (b * 24 + t) * 64 * 136
            w_dn[e, off:off+128] = (rng.standard_normal(64) * 0.05).astype(np.float16).view(np.uint8)
w_f = w_dn.reshape(-1)
qa = np.zeros(36864, dtype=np.uint8)
qa_u32 = qa.view(np.uint32)
for q in range(64):
    h = (rng.standard_normal(256) * 0.3).astype(np.float16).view(np.uint32)
    r = (rng.standard_normal(256) * 0.05).astype(np.float16).view(np.uint32)
    qa_u32[q*144:q*144+128] = h
    qa_u32[q*144+128:q*144+136] = np.ones(8, dtype=np.float32).view(np.uint32)
    # Wait: xh is 0..63, xr is 64..127!
    qa_u32[q*144:q*144+64] = (rng.standard_normal(128) * 0.3).astype(np.float16).view(np.uint32)
    qa_u32[q*144+64:q*144+128] = (rng.standard_normal(128) * 0.05).astype(np.float16).view(np.uint32)

ka = struct.pack('<7Q2I', S(1), S(2), 0, S(4), S(5), S(6), S(7), stride, 0x534C3634)

def run_one(hsaco, kname):
    part = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    sync = np.zeros(1536, dtype=np.uint8)
    out  = np.zeros(1536 * 4, dtype=np.uint8)
    mem = [(S(1), w_f), (S(2), ids.view(np.uint8)), (S(4), qa), (S(5), part), (S(6), sync), (S(7), out)]
    r = card.launch(isa.Code(hsaco), kname, ka, (768*128,1,1), (128,1,1), mem, threads=4, dry=False)
    return r, out, int(np.sum(sync.view(np.uint32) != 0))

r0, out0, snz0 = run_one(f'{M_SL}/vj_hy41_down_sl_23.hsaco', 'vj_hy41_down_sl_23')
print(f'REF  sl768_23: us={r0["us"]:5.2f} alu={r0["alu"]/1e3:5.0f}k lds={r0["lds"]/1e3:5.1f}k dram={r0["dram_b"]/1e6:5.2f}MB l2={r0["l2_b"]/1e6:5.2f}MB l1={r0["l1_b"]/1e6:5.2f}MB smem={r0["stall_mem"]/1e6:5.2f}M slds={r0["stall_lds"]/1e6:4.2f}M', flush=True)

for mode, desc in [(1, 'tab32_nocfl'), (2, 'hybrid_32_256'), (3, 'tile_first')]:
    kn = f'vj_hy41_down_v4_m{mode}_23'
    r, out, snz = run_one(f'{M_V4}/{kn}.hsaco', kn)
    diff = int(np.sum(out0.view(np.uint32) != out.view(np.uint32)))
    nan = int(np.sum(~np.isfinite(out.view(np.float32))))
    print(f'M{mode} {desc:14s}: us={r["us"]:5.2f} ({(r["us"]-r0["us"])/r0["us"]*100:+5.1f}%) diff={diff}/1536 snz={snz} nan={nan} '
          f'alu={r["alu"]/1e3:5.0f}k lds={r["lds"]/1e3:5.1f}k dram={r["dram_b"]/1e6:5.2f}MB l2={r["l2_b"]/1e6:5.2f}MB l1={r["l1_b"]/1e6:5.2f}MB '
          f'smem={r["stall_mem"]/1e6:5.2f}M slds={r["stall_lds"]/1e6:4.2f}M', flush=True)
