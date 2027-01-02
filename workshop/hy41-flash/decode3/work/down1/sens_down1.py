#!/usr/bin/env python3
"""SIM_PAR sensitivity sweep for Race B one-row expert down kernels (down23, down21, down18)."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(42)
S = lambda i: 0x100000000000 + i * 0x010000000000

M = '/srv/dev-bulk/builds/hy41/draft2/eng9/mod'
T = '/srv/dev-bulk/builds/hy41/decode3/down1/tr'
os.makedirs(T, exist_ok=True)

specs = [
    ('down23_iq4xs',  f'{M}/down23.hsaco', 'vj_hy41_down_row1_iq4xs',  23, 136,  60),
    ('down21_iq3s',   f'{M}/down21.hsaco', 'vj_hy41_down_row1_iq3s',   21, 110, 120),
    ('down18_iq3xxs', f'{M}/down18.hsaco', 'vj_hy41_down_unit_iq3xxs', 18,  98, 120),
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
    ('l2_10 + lds_free',   {'l2': 12000., 'lds_gap': 0, 'lat_lds': 4}),
    ('l2_10 + valu_half',  {'l2': 12000., 'valu_cost': 0.5, 'valu_gap': 0}),
    ('l2_10 + lat_low',    {'l2': 12000., 'lat_dram': 60, 'lat_l2': 50, 'lat_l1': 40}),
    ('dram10 + l2_10',     {'dram': 5600., 'l2': 12000.}),
    ('all_fast',           {'dram': 5600., 'l2': 12000., 'l1': 256., 'ta': 1, 'lds_gap': 0, 'lat_lds': 4, 'lat_dram': 40, 'lat_l2': 40, 'lat_l1': 20, 'valu_cost': 0.5, 'valu_gap': 0}),
]

ids = np.sort(rng.choice(32, 16, replace=False)).astype(np.uint32)
wt = (rng.random(16) * 0.2 + 0.01).astype(np.float32)
act = (rng.standard_normal(16 * 512) * 0.5).astype(np.float32)

results = {}
for label, hsaco, kname, fmt, bb, gx in specs:
    stride = 1536 * 2 * bb
    w = rng.integers(0, 256, 32 * stride, dtype=np.uint8)
    out = np.zeros(1536 * 4, dtype=np.uint8)
    q, rem = divmod(1536, gx)
    ka = struct.pack('<5Q4I', S(1), S(2), S(3), S(4), S(5), stride, q, rem, 0x45585031)
    mem = [(S(1), w), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)), (S(4), act.view(np.uint8)), (S(5), out)]
    code = isa.Code(hsaco)
    tr_path = f'{T}/{label}.tr'
    r0 = card.launch(code, kname, ka, (gx * 512, 1, 1), (512, 1, 1), mem, threads=4, dry=True, save=tr_path)
    print(f'BASE {label:14s}: us={r0["us"]:6.2f} alu={r0["alu"]/1e3:5.0f}k lds={r0["lds"]/1e3:5.1f}k '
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
