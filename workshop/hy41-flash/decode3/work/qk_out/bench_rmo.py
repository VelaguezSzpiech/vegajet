#!/usr/bin/env python3
"""Benchmark & BITS EQUAL verify 48-CU and 60-CU out (q8s16/q8s8) prototypes at k=4."""
import sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(23)
S = lambda i: 0x100000000000 + i * 0x010000000000
z = lambda n: np.zeros(n, np.uint8)

c_base = isa.Code('/srv/dev-bulk/builds/hy41/ffn/rows/run-walk/mod/rows_k4.hsaco')
c_rmo  = isa.Code('/srv/dev-bulk/builds/hy41/decode3/qk_out/mod/bench_rmo.hsaco')

def make_q8s(nrec):
    w = rng.integers(0, 256, nrec * 4352, dtype=np.uint8)
    r = w.reshape(-1, 4352)
    r[:, :256] = (rng.random((nrec, 128)) * 0.01 + 1e-3).astype(np.float16).view(np.uint8)
    return w

K = 4
tiles = 48
x_step = 5632
y_step = 3072

for label, W, recs in [('L30_q8s16', 16, 88), ('L1_q8s8', 8, 44)]:
    w_buf = make_q8s(tiles * recs)
    x_buf = (rng.standard_normal(K * x_step) * 0.1).astype(np.float32).view(np.uint8).copy()
    q_div, rem = divmod(recs, W)

    # Base: vj_hy41_rows_q8s{W}_k4
    ka_base = struct.pack('<4Q4QQ4I4I6I',
        S(1), 0, 0, 0,
        S(3), 0, 0, 0,
        S(2),
        tiles, tiles, tiles, tiles,
        y_step, 0, 0, 0,
        1, recs, q_div, rem, x_step, 0)
    m_base = [(S(1), w_buf), (S(2), x_buf), (S(3), z(K * y_step * 4))]
    r_base = card.launch(c_base, f'vj_hy41_rows_q8s{W}_k4', ka_base, (tiles * W * 64, 1, 1), (W * 64, 1, 1), m_base, threads=4, dry=False)
    y_ref = m_base[2][1].copy()
    print(f'\n=== {label} (W={W}, recs={recs}, k={K}) ===', flush=True)
    print(f'  {"base_q8s":18s}: {r_base["us"]:6.2f} us ( +0.0%) | alu={r_base["alu"]/1e3:6.0f}k  dram={r_base["dram_b"]/1e6:5.2f}MB  l2={r_base["l2_b"]/1e6:5.2f}MB  smem={r_base["stall_mem"]/1e6:4.2f}M  slds={r_base["stall_lds"]/1e6:4.2f}M', flush=True)

    # 48-CU candidates
    for cname in (f'rmo48_deep_w{W}_k4', f'rmo48_s0_w{W}_k4'):
        m = [(S(1), w_buf), (S(2), x_buf), (S(3), z(K * y_step * 4))]
        r = card.launch(c_rmo, cname, ka_base, (tiles * W * 64, 1, 1), (W * 64, 1, 1), m, threads=4, dry=False)
        diff = int((m[2][1] != y_ref).sum())
        pct = (r['us'] - r_base['us']) / r_base['us'] * 100.0
        print(f'  {cname:18s}: {r["us"]:6.2f} us ({pct:+5.1f}%) | {"BITS EQUAL" if diff == 0 else f"DIFF={diff}"} | alu={r["alu"]/1e3:6.0f}k  dram={r["dram_b"]/1e6:5.2f}MB  l2={r["l2_b"]/1e6:5.2f}MB  smem={r["stall_mem"]/1e6:4.2f}M  slds={r["stall_lds"]/1e6:4.2f}M', flush=True)

    # 60-CU candidates
    nw = 13 if W == 16 else 7
    ka_60 = struct.pack('<5Q6I', S(1), S(2), S(3), S(4), S(5), tiles, recs, q_div, rem, x_step, y_step)
    part_bytes = tiles * K * W * 64 * 4
    for cname in (f'rmo60_deep_w{W}_k4', f'rmo60_s0_w{W}_k4'):
        m = [(S(1), w_buf), (S(2), x_buf), (S(3), z(K * y_step * 4)), (S(4), z(part_bytes)), (S(5), z(256))]
        r = card.launch(c_rmo, cname, ka_60, (60 * nw * 64, 1, 1), (nw * 64, 1, 1), m, threads=4, dry=False)
        diff = int((m[2][1] != y_ref).sum())
        done_nz = int((m[4][1] != 0).sum())
        pct = (r['us'] - r_base['us']) / r_base['us'] * 100.0
        print(f'  {cname:18s}: {r["us"]:6.2f} us ({pct:+5.1f}%) | {"BITS EQUAL" if diff == 0 else f"DIFF={diff}"} done_nz={done_nz} | alu={r["alu"]/1e3:6.0f}k  dram={r["dram_b"]/1e6:5.2f}MB  l2={r["l2_b"]/1e6:5.2f}MB  smem={r["stall_mem"]/1e6:4.2f}M  slds={r["stall_lds"]/1e6:4.2f}M', flush=True)
