#!/usr/bin/env python3
"""Verify BITS EQUAL (dry=False) and benchmark down1_c2_{23,21,18} vs baseline down{23,21,18} across gx=60,120,180."""
import sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(42)
S = lambda i: 0x100000000000 + i * 0x010000000000

M0 = '/srv/dev-bulk/builds/hy41/draft2/eng9/mod'
M1 = '/srv/dev-bulk/builds/hy41/decode3/down1/mod'

ids = np.sort(rng.choice(32, 16, replace=False)).astype(np.uint32)
wt = (rng.random(16) * 0.2 + 0.01).astype(np.float32)
act = (rng.standard_normal(16 * 512) * 0.5).astype(np.float32)

specs = [
    ('down23_iq4xs',  f'{M0}/down23.hsaco', 'vj_hy41_down_row1_iq4xs',  f'{M1}/c2_23.hsaco', 'vj_hy41_down1_c2_iq4xs',  23, 136,  60, (60, 120, 180)),
    ('down21_iq3s',   f'{M0}/down21.hsaco', 'vj_hy41_down_row1_iq3s',   f'{M1}/c2_21.hsaco', 'vj_hy41_down1_c2_iq3s',   21, 110, 120, (60, 120, 180)),
    ('down18_iq3xxs', f'{M0}/down18.hsaco', 'vj_hy41_down_unit_iq3xxs', f'{M1}/c2_18.hsaco', 'vj_hy41_down1_c2_iq3xxs', 18,  98, 120, (60, 120, 180)),
]

bad = 0
for label, h0, k0, h1, k1, fmt, bb, gx0, gxs in specs:
    stride = 1536 * 2 * bb
    w = rng.integers(0, 256, 32 * stride, dtype=np.uint8)
    # Put valid finite FP16 scales so there are no NaNs in random weights!
    w_view = w.reshape(32, 1536, 2 * bb)
    f16_ok = (rng.random((32, 1536, 2)) * 0.05 + 1e-3).astype(np.float16).view(np.uint8).reshape(32, 1536, 2, 2)
    if fmt == 23:
        w_view[:, :, 256:258] = f16_ok[:, :, 0, :]
        w_view[:, :, 264:266] = f16_ok[:, :, 1, :]
    elif fmt == 21:
        w_view[:, :, 204:206] = f16_ok[:, :, 0, :]
        w_view[:, :, 218:220] = f16_ok[:, :, 1, :]
    elif fmt == 18:
        w_view[:, :, 192:194] = f16_ok[:, :, 0, :]
        w_view[:, :, 194:196] = f16_ok[:, :, 1, :]

    c0, c1 = isa.Code(h0), isa.Code(h1)
    q0, r0 = divmod(1536, gx0)
    ka0 = struct.pack('<5Q4I', S(1), S(2), S(3), S(4), S(5), stride, q0, r0, 0x45585031)
    out0 = np.zeros(1536 * 4, dtype=np.uint8)
    m0 = [(S(1), w), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)), (S(4), act.view(np.uint8)), (S(5), out0)]
    res0 = card.launch(c0, k0, ka0, (gx0 * 512, 1, 1), (512, 1, 1), m0, threads=4, dry=False)
    ref_f = out0.view(np.float32)
    n_nan = int(np.isnan(ref_f).sum())
    print(f'\n=== {label} (nan={n_nan}) ===', flush=True)
    print(f'  base gx={gx0:3d}: {res0["us"]:6.2f} us ( +0.0%) | alu={res0["alu"]/1e3:5.0f}k lds={res0["lds"]/1e3:5.1f}k dram={res0["dram_b"]/1e6:5.2f}MB l2={res0["l2_b"]/1e6:5.2f}MB l1={res0["l1_b"]/1e6:5.2f}MB vmem={res0["vmem"]/1e3:4.1f}k smem={res0["stall_mem"]/1e6:4.2f}M slds={res0["stall_lds"]/1e6:4.2f}M', flush=True)

    for gx in gxs:
        q, rem = divmod(1536, gx)
        ka = struct.pack('<5Q4I', S(1), S(2), S(3), S(4), S(5), stride, q, rem, 0x45585031)
        out1 = np.zeros(1536 * 4, dtype=np.uint8)
        m1 = [(S(1), w), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)), (S(4), act.view(np.uint8)), (S(5), out1)]
        res1 = card.launch(c1, k1, ka, (gx * 512, 1, 1), (512, 1, 1), m1, threads=4, dry=False)
        diff = int((out1 != out0).sum())
        ok = (diff == 0 and n_nan == 0)
        bad += (not ok)
        pct = (res1['us'] - res0['us']) / res0['us'] * 100.0
        print(f'  c2   gx={gx:3d}: {res1["us"]:6.2f} us ({pct:+5.1f}%) | {"BITS EQUAL" if ok else f"DIFF={diff}"} | alu={res1["alu"]/1e3:5.0f}k lds={res1["lds"]/1e3:5.1f}k dram={res1["dram_b"]/1e6:5.2f}MB l2={res1["l2_b"]/1e6:5.2f}MB l1={res1["l1_b"]/1e6:5.2f}MB vmem={res1["vmem"]/1e3:4.1f}k smem={res1["stall_mem"]/1e6:4.2f}M slds={res1["stall_lds"]/1e6:4.2f}M', flush=True)

print('\nPASS' if not bad else f'\nFAIL ({bad})')
sys.exit(bad)
