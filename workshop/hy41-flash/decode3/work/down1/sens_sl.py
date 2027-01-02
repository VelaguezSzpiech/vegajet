#!/usr/bin/env python3
"""SIM_PAR sensitivity + detailed metrics on vj_hy41_down_sl_{23,21,18} (768 and 384)."""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(123)
S = lambda i: 0x100000000000 + i * 0x010000000000
M_SL = '/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl'
T = '/srv/dev-bulk/builds/hy41/decode3/down1/tr_sl'
os.makedirs(T, exist_ok=True)

BB = {23: 136, 21: 110, 18: 98}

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
    ('lds_free+valu_half', {'lds_gap': 0, 'lat_lds': 4, 'valu_cost': 0.5, 'valu_gap': 0}),
    ('dram10+l2_10',       {'dram': 5600., 'l2': 12000.}),
    ('dram10+lat_low',     {'dram': 5600., 'lat_dram': 60, 'lat_l2': 50, 'lat_l1': 40}),
    ('dram10+lds_free',    {'dram': 5600., 'lds_gap': 0, 'lat_lds': 4}),
    ('all_fast',           {'dram': 5600., 'l2': 12000., 'l1': 256., 'ta': 1, 'lds_gap': 0, 'lat_lds': 4, 'lat_dram': 40, 'lat_l2': 40, 'lat_l1': 20, 'valu_cost': 0.5, 'valu_gap': 0}),
]

ids = np.sort(rng.choice(20, 16, replace=False)).astype(np.uint32)
qa = np.zeros(36864, dtype=np.uint8)
# Fill qa with plausible finite f16/f32 bytes
qa_u32 = qa.view(np.uint32)
for q in range(64):
    base = q * 144
    qa_u32[base:base+128] = 0x38003800
    qa_u32[base+128:base+136] = 0x3f800000

specs = [
    ('sl768_23', 23, 768, 128, f'{M_SL}/vj_hy41_down_sl_23.hsaco',    'vj_hy41_down_sl_23'),
    ('sl768_21', 21, 768, 128, f'{M_SL}/vj_hy41_down_sl_21.hsaco',    'vj_hy41_down_sl_21'),
    ('sl768_18', 18, 768, 128, f'{M_SL}/vj_hy41_down_sl_18.hsaco',    'vj_hy41_down_sl_18'),
    ('sl384_23', 23, 384, 256, f'{M_SL}/vj_hy41_down_sl384_23.hsaco', 'vj_hy41_down_sl384_23'),
    ('sl384_21', 21, 384, 256, f'{M_SL}/vj_hy41_down_sl384_21.hsaco', 'vj_hy41_down_sl384_21'),
    ('sl384_18', 18, 384, 256, f'{M_SL}/vj_hy41_down_sl384_18.hsaco', 'vj_hy41_down_sl384_18'),
]

results = {}
for label, fmt, gx, bs, hsaco, kname in specs:
    stride = 2 * 24 * 64 * BB[fmt]
    w_dn = rng.integers(0, 256, (20, stride), dtype=np.uint8).reshape(-1)
    part = np.zeros(24 * 32 * 64 * 4, dtype=np.uint8)
    sync = np.zeros(1536, dtype=np.uint8)
    out = np.zeros(1536 * 4, dtype=np.uint8)
    ka = struct.pack('<7Q2I', S(1), S(2), 0, S(4), S(5), S(6), S(7), stride, 0x534C3634)
    mem = [(S(1), w_dn), (S(2), ids.view(np.uint8)), (S(4), qa), (S(5), part), (S(6), sync), (S(7), out)]
    tr_path = f'{T}/{label}.tr'
    r0 = card.launch(isa.Code(hsaco), kname, ka, (gx * bs, 1, 1), (bs, 1, 1), mem, threads=4, dry=False, save=tr_path)
    print(f'BASE {label:10s}: us={r0["us"]:6.2f} alu={r0["alu"]/1e3:5.0f}k lds={r0["lds"]/1e3:5.1f}k '
          f'dram={r0["dram_b"]/1e6:5.2f}MB l2={r0["l2_b"]/1e6:5.2f}MB l1={r0["l1_b"]/1e6:5.2f}MB '
          f'vmem={r0["vmem"]/1e3:5.1f}k ta={r0["ta"]/1e3:5.0f}k start={r0["start_us"]:.2f} '
          f'at_once={r0["at_once"]:.1f} smem={r0["stall_mem"]/1e6:4.2f}M slds={r0["stall_lds"]/1e6:4.2f}M '
          f'sbar={r0.get("stall_bar",0)/1e6:4.2f}M', flush=True)
    st = card.Stored(tr_path)
    results[label] = st.play([p for _, p in knobs], threads=4)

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

for grp in ('sl768', 'sl384'):
    b23, b21, b18 = results[f'{grp}_23'][0]['us'], results[f'{grp}_21'][0]['us'], results[f'{grp}_18'][0]['us']
    print(f'\n41-layer weighted {grp}: 23*{b23:.2f} + 11*{b21:.2f} + 7*{b18:.2f} = {23*b23+11*b21+7*b18:.1f} us/step', flush=True)
