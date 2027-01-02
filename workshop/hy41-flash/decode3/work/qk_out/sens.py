#!/usr/bin/env python3
"""Fast SIM_PAR sensitivity sweep using card.Stored (exact same 10 knobs as draft2/work/dssens.sh):
  1) vj_hy41_rm_qk (L30 nh=22, L1 nh=11, k=4)
  2) out: vj_hy41_rows_q8s16_k4 (L30 48x88) and vj_hy41_rows_q8s8_k4 (L1 48x44)
"""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

KNOBS = [
    ('base', {}),
    ('local free', {'lds_gap': 0, 'lat_lds': 4}),
    ('card memory x10', {'dram': 5600}),
    ('level 2 x10', {'l2': 12000}),
    ('level 1 x4', {'l1': 256}),
    ('loads faster start', {'ta': 1}),
    ('latency memory low', {'lat_dram': 60, 'lat_l2': 50, 'lat_l1': 40}),
    ('latency scalar low', {'lat_sm': 4, 'lat_sm_miss': 8}),
    ('l2 lat low only', {'lat_l2': 50}),
    ('arith half', {'valu_cost': 0.5, 'valu_gap': 0}),
]

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
TR = '/srv/dev-bulk/builds/hy41/decode3/qk_out/tr'
os.makedirs(TR, exist_ok=True)

rng = np.random.default_rng(7)
f32 = lambda n, s=0.1: (rng.standard_normal(n) * s).astype(np.float32).view(np.uint8).copy()
z = lambda n: np.zeros(n, np.uint8)
S = lambda i: 0x100000000000 + i * 0x010000000000

B = '/srv/dev-bulk/builds/hy41'
c_rm = isa.Code(B + '/decode3/rmc/mod/vj_hy41_rm.hsaco')
c_rw = isa.Code(B + '/ffn/rows/run-walk/mod/rows_k4.hsaco')

def make_q8s(nrec):
    w = rng.integers(0, 256, nrec * 4352, dtype=np.uint8)
    r = w.reshape(-1, 4352)
    r[:, :256] = (rng.random((nrec, 128)) * 0.01 + 1e-3).astype(np.float16).view(np.uint8)
    return w

def rec_qk(tag, nh, sparse):
    qb = make_q8s(nh * 4 * 16)
    kb = make_q8s(nh * 8 * 3)
    kLinRow = 3 * 512 + 64
    qd_step = 1088 * 4
    rope_step = 64 * 4
    part_step = nh * kLinRow * 4
    kv_step = 576 * 4
    qa_step = 1024 * 4
    qr_step = 1024 * 4
    cache_sz = 1024 * 576 * 2 if not sparse else 4096 * 576 * 2
    mem = [
        (S(1), qb), (S(2), kb),
        (S(3), f32(4 * (qd_step // 4))),
        (S(4), f32(4 * 64)),
        (S(5), z(4 * part_step)),
        (S(6), f32(4 * 576)),
        (S(7), f32(512)),
        (S(8), z(cache_sz)),
        (S(9), f32(4 * 1024)),
        (S(10), f32(1024)),
        (S(11), z(4 * 1024 * 4)),
    ]
    qr_va = S(11) if sparse else 0
    qa_va = S(9) if sparse else 0
    qan_va = S(10) if sparse else 0
    ka = struct.pack('<11Q4I6I',
        S(1), S(2), S(3), S(4), S(5),
        S(6), S(7), S(8), qa_va, qan_va, qr_va,
        nh, 200, sparse, 0,
        qd_step // 64, rope_step // 64, part_step // 64, kv_step // 64,
        (qa_step // 64) if sparse else 0, (qr_step // 64) if sparse else 0)
    gy = 4 * nh + 1
    path = f'{TR}/{tag}.tr'
    res = card.launch(c_rm, 'vj_hy41_rm_qk', ka, (4 * 512, gy, 1), (512, 1, 1), mem, threads=4, dry=True, save=path)
    return path, res

def rec_out(tag, recs, W):
    tiles = 48
    w = make_q8s(tiles * recs)
    xs, ys = 5632, 3072
    mem = [(S(1), w), (S(2), f32(4 * xs)), (S(3), z(4 * ys * 4))]
    ka = struct.pack('<9Q8I6I', S(1), 0, 0, 0, S(3), 0, 0, 0, S(2),
                     tiles, tiles, tiles, tiles, ys, 0, 0, 0,
                     1, recs, recs // W, recs % W, xs, 0)
    kname = f'vj_hy41_rows_q8s{W}_k4'
    path = f'{TR}/{tag}.tr'
    res = card.launch(c_rw, kname, ka, (tiles * W * 64, 1, 1), (W * 64, 1, 1), mem, threads=4, dry=True, save=path)
    return path, res

targets = [
    ('rm_qk_L30', *rec_qk('rm_qk_L30', 22, 0)),
    ('rm_qk_L1',  *rec_qk('rm_qk_L1',  11, 1)),
    ('out_L30_q8s16', *rec_out('out_L30_q8s16', 88, 16)),
    ('out_L1_q8s8',   *rec_out('out_L1_q8s8',   44, 8)),
]

pars = [p for _, p in KNOBS]
results = {}
for tag, path, base_res in targets:
    st = card.Stored(path)
    results[tag] = st.play(pars, threads=4)
    print(f'BASE {tag:15s}: us={base_res["us"]:5.2f}  valu={base_res["valu"]*100:4.1f}%  l2={base_res["l2"]*100:4.1f}%  dram={base_res["dram"]*100:4.1f}%  lds={base_res["lds"]*100:4.1f}%  occ={base_res["occ"]:.1f}', flush=True)

print('\n=== SIM_PAR SENSITIVITY TABLE (us, k=4, delta vs base) ===')
print(f'  {"knob":20s} | {"rm_qk L30":>14s} | {"rm_qk L1":>14s} | {"out L30 q8s16":>14s} | {"out L1 q8s8":>14s}')
print('  ' + '-' * 88)
for i, (name, _) in enumerate(KNOBS):
    cols = []
    for tag, _, _ in targets:
        u = results[tag][i]['us']
        b = results[tag][0]['us']
        pct = (u - b) / b * 100.0
        cols.append(f'{u:5.2f} ({pct:+5.1f}%)')
    print(f'  {name:20s} | ' + ' | '.join(cols), flush=True)
