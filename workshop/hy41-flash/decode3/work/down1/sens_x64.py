#!/usr/bin/env python3
"""SIM_PAR + SIM_TL + BITS EQUAL baseline on split's vj_hy41_down_x64_{23,21,18}."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(42)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_REF = '/srv/dev-bulk/builds/hy41/draft2/eng9/mod'
M_X64 = '/srv/dev-bulk/builds/hy41/draft2/eng11/mod'
T = '/srv/dev-bulk/builds/hy41/decode3/down1/tr'
os.makedirs(T, exist_ok=True)

def pack_down_x64_expert(raw_e, fmt):
    # raw_e: shape (1536, 2, bb) uint8
    bb = {23: 136, 21: 110, 18: 98}[fmt]
    tb = 64 * bb
    dst = np.zeros((2, 24, tb), dtype=np.uint8)
    for b in range(2):
        for t in range(24):
            p = raw_e[t*64:(t+1)*64, b, :]  # (64, bb)
            d = dst[b, t]
            if fmt == 23:
                d[0:128] = p[:, 0:2].reshape(-1)
                d[128:256] = p[:, 2:4].reshape(-1)
                d[256:512] = p[:, 4:8].reshape(-1)
                # pack_x64_tile for fmt==23: byte j of 16 holds weights 2j (low) and 2j+1 (high)
                # p[:, 8 + g*16 + 0..15]:
                q = p[:, 8:136].reshape(64, 8, 16)  # (64, 8, 16)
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
                    d[gp+512:gp+768] = p[:, 74+g*4:78+g*4].reshape(-1)
            elif fmt == 18:
                d[0:128] = p[:, 0:2].reshape(-1)
                for g in range(8):
                    gp = 128 + g * 768
                    d[gp:gp+256] = p[:, 2+g*8:6+g*8].reshape(-1)
                    d[gp+256:gp+512] = p[:, 6+g*8:10+g*8].reshape(-1)
                    d[gp+512:gp+768] = p[:, 66+g*4:70+g*4].reshape(-1)
    return dst.reshape(-1)

specs = [
    ('x64_23', 23, 136, f'{M_REF}/down23.hsaco', 'vj_hy41_down_row1_iq4xs',  60, f'{M_X64}/vj_hy41_down_x64_23.hsaco', 'vj_hy41_down_x64_23'),
    ('x64_21', 21, 110, f'{M_REF}/down21.hsaco', 'vj_hy41_down_row1_iq3s',  120, f'{M_X64}/vj_hy41_down_x64_21.hsaco', 'vj_hy41_down_x64_21'),
    ('x64_18', 18,  98, f'{M_REF}/down18.hsaco', 'vj_hy41_down_unit_iq3xxs',120, f'{M_X64}/vj_hy41_down_x64_18.hsaco', 'vj_hy41_down_x64_18'),
]

knobs = [
    ('base',               {}),
    ('local free',         {'lds_gap': 0, 'lat_lds': 4}),
    ('card memory x10',    {'dram': 5600.}),
    ('level 2 x10',        {'l2': 12000.}),
    ('level 1 x4',         {'l1': 256.}),
    ('loads faster start', {'ta': 1}),
    ('latency memory low', {'lat_dram': 60, 'lat_l2': 50, 'lat_l1': 40}),
    ('latency scalar low', {'lat_sm': 4, 'lat_sm_miss': 8}),
    ('l2 lat low only',    {'lat_l2': 50}),
    ('arith half',         {'valu_cost': 0.5, 'valu_gap': 0}),
    ('salu half',          {'salu_cost': 0.5}),
    ('l2_10 + lds_free',   {'l2': 12000., 'lds_gap': 0, 'lat_lds': 4}),
    ('l2_10 + valu_half',  {'l2': 12000., 'valu_cost': 0.5, 'valu_gap': 0}),
    ('l2_10 + lat_low',    {'l2': 12000., 'lat_dram': 60, 'lat_l2': 50, 'lat_l1': 40}),
    ('dram10 + l2_10',     {'dram': 5600., 'l2': 12000.}),
    ('all_fast',           {'dram': 5600., 'l2': 12000., 'l1': 256., 'ta': 1, 'lds_gap': 0, 'lat_lds': 4, 'lat_dram': 40, 'lat_l2': 40, 'lat_l1': 20, 'valu_cost': 0.5, 'valu_gap': 0}),
]

ids = np.sort(rng.choice(32, 16, replace=False)).astype(np.uint32)
wt = (rng.random(16) * 0.2 + 0.01).astype(np.float32)
act = (rng.standard_normal(16 * 512) * 0.5).astype(np.float32)
# Make small sub-block too so boost==65536 path is exercised!
act[3 * 512 + 32 : 3 * 512 + 48] *= 1e-3

results = {}
for label, fmt, bb, ref_hsaco, ref_k, ref_gx, x64_hsaco, x64_k in specs:
    stride = 1536 * 2 * bb
    w_raw = rng.integers(0, 256, (32, 1536, 2, bb), dtype=np.uint8)
    # Clean FP16 d scales (bytes 0:2) so no NaN/Inf/subnormal weirdness
    d_vals = (rng.standard_normal((32, 1536, 2)) * 0.05).astype(np.float16).view(np.uint8).reshape(32, 1536, 2, 2)
    w_raw[:, :, :, 0:2] = d_vals

    # Pack active experts
    w_x64 = np.zeros((32, stride), dtype=np.uint8)
    for e in ids:
        w_x64[e] = pack_down_x64_expert(w_raw[e], fmt)

    # 1. Reference BITS
    out_ref = np.zeros(1536 * 4, dtype=np.uint8)
    q, rem = divmod(1536, ref_gx)
    ka_ref = struct.pack('<5Q4I', S(1), S(2), S(3), S(4), S(5), stride, q, rem, 0x45585031)
    mem_ref = [(S(1), w_raw.reshape(-1)), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)), (S(4), act.view(np.uint8)), (S(5), out_ref)]
    card.launch(isa.Code(ref_hsaco), ref_k, ka_ref, (ref_gx * 512, 1, 1), (512, 1, 1), mem_ref, threads=4, dry=False)

    # 2. x64 BITS + timing
    part = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    sync = np.zeros(256, dtype=np.uint8)
    out_x64 = np.zeros(1536 * 4, dtype=np.uint8)
    ka_x64 = struct.pack('<7Q2I', S(1), S(2), S(3), S(4), S(5), S(6), S(7), stride, 0x58363444)
    mem_x64 = [
        (S(1), w_x64.reshape(-1)), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)),
        (S(4), act.view(np.uint8)), (S(5), part), (S(6), sync), (S(7), out_x64),
    ]
    code_x64 = isa.Code(x64_hsaco)
    tr_path = f'{T}/{label}.tr'
    r0 = card.launch(code_x64, x64_k, ka_x64, (768 * 128, 1, 1), (128, 1, 1), mem_x64, threads=4, dry=False, save=tr_path)
    diff_bits = int(np.sum(out_ref.view(np.uint32) != out_x64.view(np.uint32)))
    sync_nz = int(np.sum(sync.view(np.uint32) != 0))
    nans = int(np.sum(~np.isfinite(out_x64.view(np.float32))))
    print(f'BASE {label:8s}: us={r0["us"]:6.2f} diff_bits={diff_bits}/1536 sync_nz={sync_nz} nans={nans} '
          f'alu={r0["alu"]/1e3:5.0f}k lds={r0["lds"]/1e3:5.1f}k '
          f'dram={r0["dram_b"]/1e6:5.2f}MB l2={r0["l2_b"]/1e6:5.2f}MB l1={r0["l1_b"]/1e6:5.2f}MB '
          f'vmem={r0["vmem"]/1e3:5.1f}k ta={r0["ta"]/1e3:5.0f}k start={r0["start_us"]:.2f} '
          f'at_once={r0["at_once"]:.1f} smem={r0["stall_mem"]/1e6:4.2f}M slds={r0["stall_lds"]/1e6:4.2f}M', flush=True)
    st = card.Stored(tr_path)
    res = st.play([p for _, p in knobs], threads=4)
    results[label] = res

print('\n=== SIM_PAR SENSITIVITY TABLE (us, delta vs base) ===')
hdr = f'  {"knob":20s} | ' + ' | '.join(f'{s[0]:14s}' for s in specs)
print(hdr)
print('  ' + '-' * (len(hdr) - 2))
for i, (kname, _) in enumerate(knobs):
    cols = []
    for s in specs:
        b = results[s[0]][0]['us']
        u = results[s[0]][i]['us']
        cols.append(f'{u:5.2f} ({(u-b)/b*100:+5.1f}%)')
    print(f'  {kname:20s} | ' + ' | '.join(cols), flush=True)
b23, b21, b18 = results['x64_23'][0]['us'], results['x64_21'][0]['us'], results['x64_18'][0]['us']
print(f'\n41-layer weighted base: 23*{b23:.2f} + 11*{b21:.2f} + 7*{b18:.2f} = {23*b23+11*b21+7*b18:.1f} us/step', flush=True)
