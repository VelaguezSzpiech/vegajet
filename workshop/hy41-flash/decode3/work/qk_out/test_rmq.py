#!/usr/bin/env python3
"""Verify vj_hy41_rmq_k{2,3,4} BITS EQUAL against k one-row vj_hy41_lin_qk AND benchmark against vj_hy41_rm_qk."""
import sys, struct, zlib
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(11)
f32 = lambda n, s=0.1: (rng.standard_normal(n) * s).astype(np.float32).view(np.uint8).copy()
z = lambda n: np.zeros(n, np.uint8)
S = lambda i: 0x100000000000 + i * 0x010000000000

B = '/srv/dev-bulk/builds/hy41'
c_lin = isa.Code(B + '/decode3/rmc/mod/vj_hy41_lin.hsaco')
c_rm  = isa.Code(B + '/decode3/rmc/mod/vj_hy41_rm.hsaco')
c_rmq = isa.Code(B + '/decode3/qk_out/mod/vj_hy41_rmq.hsaco')

def make_q8s(nrec):
    w = rng.integers(0, 256, nrec * 4352, dtype=np.uint8)
    r = w.reshape(-1, 4352)
    r[:, :256] = (rng.random((nrec, 128)) * 0.01 + 1e-3).astype(np.float16).view(np.uint8)
    return w

bad = 0
for label, nh, sparse, pos in [('L30_win', 22, 0, 200), ('L1_sp', 11, 1, 200), ('L1_sp_p1021', 11, 1, 1021)]:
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

    # Make qd[kQRank .. kQRank+15] positive sums of squares so rsqrt is finite
    qd_f = (rng.standard_normal((4, qd_step // 4)) * 0.1).astype(np.float32)
    for r in range(4):
        qd_f[r, 1024:1040] = (rng.random(16) * 5.0 + 0.5).astype(np.float32)
    qd_b = qd_f.view(np.uint8).reshape(-1).copy()

    base_mem = [
        (S(1), qb), (S(2), kb),
        (S(3), qd_b),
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

    for K in (2, 3, 4):
        if label == 'L1_sp_p1021' and K != 4:
            continue
        def clone_mem():
            return [(v, x if v in (S(1), S(2)) else x.copy()) for v, x in base_mem]

        # 1) K one-row vj_hy41_lin_qk launches
        m_one = clone_mem()
        t_one = 0.0
        for r in range(K):
            ka1 = struct.pack('<11Q4I',
                S(1), S(2), S(3) + r * qd_step, S(4) + r * rope_step, S(5) + r * part_step,
                S(6) + r * kv_step, S(7), S(8),
                (qa_va + r * qa_step) if sparse else 0, qan_va,
                (qr_va + r * qr_step) if sparse else 0,
                nh, pos + r, sparse, 0)
            res1 = card.launch(c_lin, 'vj_hy41_lin_qk', ka1, ((4 * nh + 1) * 512, 1, 1), (512, 1, 1), m_one, threads=4, dry=False)
            t_one += res1['us']

        # RmQkKA for both rm_qk and rmq_kK
        ka_rm = struct.pack('<11Q4I6I',
            S(1), S(2), S(3), S(4), S(5),
            S(6), S(7), S(8), qa_va, qan_va, qr_va,
            nh, pos, sparse, 0,
            qd_step // 64, rope_step // 64, part_step // 64, kv_step // 64,
            (qa_step // 64) if sparse else 0, (qr_step // 64) if sparse else 0)

        # 2) Old vj_hy41_rm_qk
        m_old = clone_mem()
        res_old = card.launch(c_rm, 'vj_hy41_rm_qk', ka_rm, (K * 512, 4 * nh + 1, 1), (512, 1, 1), m_old, threads=4, dry=False)

        # 3) New vj_hy41_rmq_kK
        m_new = clone_mem()
        gx_new = 4 * nh + (max(0, 3 * nh - 60) if K == 4 else 0) + K
        res_new = card.launch(c_rmq, f'vj_hy41_rmq_k{K}', ka_rm, (gx_new * 512, 1, 1), (512, 1, 1), m_new, threads=4, dry=False)

        diff_one = {hex(v): int((x != y).sum()) for (v, x), (_, y) in zip(m_one, m_new) if (x != y).any()}
        diff_old = {hex(v): int((x != y).sum()) for (v, x), (_, y) in zip(m_old, m_new) if (x != y).any()}
        # Check non-zero written & 0 NaN in part
        part_arr = m_new[4][1][:K * part_step].view(np.float32)
        n_nan = int(np.isnan(part_arr).sum())
        n_nz = int((part_arr != 0).sum())
        ok = (not diff_one) and (not diff_old) and (n_nan == 0) and (n_nz > 0)
        bad += (not ok)
        pct = (res_new['us'] - res_old['us']) / res_old['us'] * 100.0
        print(f'{label:11s} k={K} | {"BITS EQUAL" if ok else "DIFF!"} (diff1={diff_one or 0}, diff_rm={diff_old or 0}, nan={n_nan}) '
              f'| one={t_one:5.2f}  rm_qk={res_old["us"]:5.2f}  rmq={res_new["us"]:5.2f} us ({pct:+5.1f}%) '
              f'| l2={res_new["l2_b"]/1e6:.2f}MB dram={res_new["dram_b"]/1e6:.2f}MB', flush=True)

print('PASS' if not bad else 'FAIL')
sys.exit(bad)
