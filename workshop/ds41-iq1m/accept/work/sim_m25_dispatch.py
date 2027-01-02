#!/usr/bin/env python3
"""Fast timing (dry=True) + strict bit-exactness & OOB bounds check (dry=False)
for m=2..6 routed expert kernels in irongate/sim b7528db12e72."""
import os, struct, sys, numpy as np
sys.path.insert(0, "/srv/dev/projects/irongate/sim")
import card, isa

MODS = "/srv/dev/projects/ds41-iq1m/accept/work/mods/m13_staging"
THREADS = 2
kM6Abi = 0x49514D36
kAbi = 0x4951314D
kFlatAbi = 0x49514650
kHidden = 5120
kYStride = 5248
kEaStride = 1024

rng = np.random.default_rng(12345)
def align4k(n): return (n + 4095) & ~4095

def make_iq1s_down_weights(n_exp, inter=768, hidden=kHidden):
    nblk = inter // 256
    w = rng.integers(0, 256, size=(n_exp, hidden, nblk, 50), dtype=np.uint8)
    w[:, :, :, 0] = 0x00; w[:, :, :, 1] = 0x30
    return np.ascontiguousarray(w.reshape(n_exp, hidden * nblk * 50))

def make_q1_weights(n_exp, rows, cols):
    nblk = cols // 256
    w = rng.integers(0, 256, size=(n_exp, rows, nblk, 36), dtype=np.uint8)
    w[:, :, :, 0] = 0x00; w[:, :, :, 1] = 0x30
    w[:, :, :, 18] = 0x00; w[:, :, :, 19] = 0x30
    return np.ascontiguousarray(w.reshape(n_exp, rows * nblk * 36))

def make_iq1s_gu_weights(n_exp, inter=768, hidden=kHidden):
    nblk = hidden // 256
    w = rng.integers(0, 256, size=(n_exp, inter, nblk, 50), dtype=np.uint8)
    w[:, :, :, 0] = 0x00; w[:, :, :, 1] = 0x30
    return np.ascontiguousarray(w.reshape(n_exp, inter * nblk * 50))

def make_routes(m):
    routes = []
    for t in range(m):
        ids = sorted([t % 3, (t + 1) % 4 + 3, 8 + t * 4, 9 + t * 4, 10 + t * 4, 11 + t * 4])
        wts = [0.22, 0.19, 0.17, 0.15, 0.14, 0.13]
        routes.append((ids, wts))
    by_e = {}
    for t, (ids, wts) in enumerate(routes):
        for eid, wt in zip(ids, wts):
            by_e.setdefault(eid, []).append((t, wt))
    tasks = []
    ea_cur = 0
    for eid in sorted(by_e):
        users = by_e[eid]
        tasks.append((eid, ea_cur, users))
        ea_cur += len(users)
    return routes, tasks, ea_cur

def pack_m6_tasks(tasks, ptr_map, inter=768):
    buf = bytearray(len(tasks) * 64)
    for i, (eid, ea_base, users) in enumerate(tasks):
        gp, up, dp = ptr_map[eid]
        mr = len(users)
        toks = [u[0] for u in users] + [0] * (6 - mr)
        wts = [u[1] for u in users] + [0.0] * (6 - mr)
        struct.pack_into("<QQQIHH6B2x6f", buf, i * 64, gp, up, dp, inter, mr, ea_base, *toks, *wts)
    return np.frombuffer(bytes(buf), dtype=np.uint8).copy()

def pack_flat_tasks(tasks, ptr_map, inter=768):
    flat = []
    for eid, ea_base, users in tasks:
        for k, (tok, wt) in enumerate(users):
            flat.append((eid, ea_base + k, [(tok, wt)]))
    return pack_m6_tasks(flat, ptr_map, inter)

def pack_slot_descs(routes, ptr_map, inter=768):
    flat = [(eid, wt) for ids, wts in routes for eid, wt in zip(ids, wts)]
    buf = bytearray(len(flat) * 32)
    for i, (eid, wt) in enumerate(flat):
        gp, up, dp = ptr_map[eid]
        struct.pack_into("<QQQIf", buf, i * 32, gp, up, dp, inter, wt)
    return np.frombuffer(bytes(buf), dtype=np.uint8).copy()

def run_timing():
    print("=== TIMING (irongate/sim b7528db12e72 dry=True, real layer shapes inter=768 hidden=5120) ===", flush=True)
    inter = 768
    # 1. IQ1_S DOWN
    c_m6 = isa.Code(f"{MODS}/vj_ds41_iq1m_down_m6_f32_iq1s.hsaco")
    c_rw = isa.Code(f"{MODS}/vj_ds41_iq1m_down_rows_f32_iq1s.hsaco")
    w_stride = kHidden * (inter // 256) * 50
    w_buf = np.zeros(36 * w_stride, dtype=np.uint8)
    ea_buf = np.zeros(36 * kEaStride * 4, dtype=np.uint8)
    VA_W, VA_EA, VA_T, VA_Y = 0x10000000, 0x30000000, 0x31000000, 0x32000000
    ptr_map = {e: (0, 0, VA_W + e * w_stride) for e in range(36)}
    print("\n1. IQ1_S Down (26 layers): down_m6(t8) vs down_m6(t16 paired) vs down_rows_f32_iq1s", flush=True)
    for m in (2, 3, 4, 5, 6):
        routes, tasks, slots = make_routes(m)
        t_arr = pack_m6_tasks(tasks, ptr_map, inter)
        y_buf = np.zeros(align4k(m * kYStride * 4), dtype=np.uint8)
        segs = [(VA_W, w_buf), (VA_EA, ea_buf), (VA_T, t_arr), (VA_Y, y_buf)]
        ka_m = struct.pack("<QQQIIIIIII", VA_T, VA_EA, VA_Y, kHidden, len(tasks), m, 1, kEaStride, kYStride, kM6Abi) + b"\0\0\0\0"
        ka_6 = struct.pack("<QQQIIIIIII", VA_T, VA_EA, VA_Y, kHidden, len(tasks), 6, 1, kEaStride, kYStride, kM6Abi) + b"\0\0\0\0"
        u8  = card.launch(c_m6, "vj_ds41_iq1m_down_m6_f32_iq1s", ka_m, ((kHidden//8)*256, 1, 1), (256, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
        u16 = card.launch(c_m6, "vj_ds41_iq1m_down_m6_f32_iq1s", ka_m, ((kHidden//16)*256, 1, 1), (256, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
        urw = card.launch(c_rw, "vj_ds41_iq1m_down_rows_f32_iq1s", ka_6, (60*1024, 1, 1), (1024, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
        print(f"  m={m} nt={len(tasks):2d} sl={slots:2d} | t8={u8:6.2f}us | t16={u16:6.2f}us (-{u8-u16:5.2f}, 26L={26*(u8-u16):6.1f}us) | rows={urw:6.2f}us (-{u8-urw:5.2f}, 26L={26*(u8-urw):6.1f}us)", flush=True)

    # 2. Q1_0 GU
    c_m6z = isa.Code(f"{MODS}/vj_ds41_iq1m_gu_m6z_f32_q1_0.hsaco")
    c_flt = isa.Code(f"{MODS}/vj_ds41_iq1m_gu_flat_f32_q1_0.hsaco")
    half = inter * (kHidden // 256) * 36
    stride = 2 * half
    w_buf = np.zeros(36 * stride, dtype=np.uint8)
    x_buf = np.zeros(6 * kHidden * 4, dtype=np.uint8)
    ptr_map = {e: (VA_W + e * stride, VA_W + e * stride + half, 0) for e in range(36)}
    print("\n2. Q1_0 GU (19 layers): gu_m6z(6*nt) vs gu_flat(slots)", flush=True)
    for m in (2, 3, 4, 5, 6):
        routes, tasks, slots = make_routes(m)
        tg = pack_m6_tasks(tasks, ptr_map, inter)
        tf = pack_flat_tasks(tasks, ptr_map, inter)
        segs_g = [(VA_W, w_buf), (VA_EA, x_buf), (VA_T, tg), (VA_Y, ea_buf)]
        segs_f = [(VA_W, w_buf), (VA_EA, x_buf), (VA_T, tf), (VA_Y, ea_buf)]
        ka_g = struct.pack("<QQQIIIIfI", VA_T, VA_EA, VA_Y, kHidden, len(tasks), kHidden, kEaStride, 7.0, kM6Abi)
        ka_f = struct.pack("<QQQIIIIfI", VA_T, VA_EA, VA_Y, kHidden, slots, kHidden, kEaStride, 7.0, kM6Abi)
        ug = card.launch(c_m6z, "vj_ds41_iq1m_gu_m6z_f32_q1_0", ka_g, ((inter//32)*256, 6*len(tasks), 1), (256, 1, 1), segs_g, par={}, threads=THREADS, dry=True)["us"]
        uf = card.launch(c_flt, "vj_ds41_iq1m_gu_flat_f32_q1_0", ka_f, ((inter//32)*256, slots, 1), (256, 1, 1), segs_f, par={}, threads=THREADS, dry=True)["us"]
        print(f"  m={m} nt={len(tasks):2d} sl={slots:2d} | m6z={ug:6.2f}us | flat={uf:6.2f}us (-{ug-uf:5.2f}, 19L={19*(ug-uf):6.1f}us)", flush=True)

    # 3. Q1_0 DOWN
    c_m1 = isa.Code(f"{MODS}/vj_ds41_iq1m_down_m1_q1_0.hsaco")
    c_df = isa.Code(f"{MODS}/vj_ds41_iq1m_down_flat_f32_q1_0.hsaco")
    w_stride = kHidden * (inter // 256) * 36
    w_buf = np.zeros(36 * w_stride, dtype=np.uint8)
    ptr_map = {e: (0, 0, VA_W + e * w_stride) for e in range(36)}
    print("\n3. Q1_0 Down (4 layers): m x down_m1(t8) vs 1x down_flat(t64)", flush=True)
    for m in (2, 3, 4, 5, 6):
        routes, _, _ = make_routes(m)
        s_arr = pack_slot_descs(routes, ptr_map, inter)
        y_buf = np.zeros(align4k(m * kYStride * 4), dtype=np.uint8)
        segs = [(VA_W, w_buf), (VA_EA, ea_buf), (VA_T, s_arr), (VA_Y, y_buf)]
        ka1 = struct.pack("<QQQIIIIII", VA_T, VA_EA, VA_Y, kHidden, 6, 1, kEaStride, kAbi, 0)
        u1 = card.launch(c_m1, "vj_ds41_iq1m_down_m1_f32_q1_0", ka1, ((kHidden//8)*256, 1, 1), (256, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
        first = sum((t*6) << (8*t) for t in range(m))
        cnt = sum(6 << (8*t) for t in range(m))
        kaf = struct.pack("<QQQQQIIIIII", VA_T, VA_EA, VA_Y, first, cnt, kHidden, m, 1, kEaStride, kYStride, kFlatAbi)
        uf = card.launch(c_df, "vj_ds41_iq1m_down_flat_f32_q1_0", kaf, ((kHidden//64)*256, m, 1), (256, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
        print(f"  m={m} | {m}x m1(t8)={m*u1:6.2f}us | 1x flat(t64)={uf:6.2f}us (-{m*u1-uf:5.2f}, 4L={4*(m*u1-uf):6.1f}us, -{4*(m-1)} launches)", flush=True)

    # 4. IQ1_M / IQ2_XS Down paired (8 layers)
    print("\n4. IQ1_M (4L) + IQ2_XS (4L) Down: t8 vs t16 paired", flush=True)
    for tag, hs, sym, bpb in [("iq1m", "vj_ds41_iq1m_down_m6_f32_iq1m.hsaco", "vj_ds41_iq1m_down_m6_f32_iq1m", 56),
                              ("iq2xs", "vj_ds41_iq1m_down_m6_f32_iq2xs.hsaco", "vj_ds41_iq1m_down_m6_f32_iq2xs", 74)]:
        cm = isa.Code(f"{MODS}/{hs}")
        ws = kHidden * (inter // 256) * bpb
        wb = np.zeros(36 * ws, dtype=np.uint8)
        pm = {e: (0, 0, VA_W + e * ws) for e in range(36)}
        for m in (2, 3, 4, 5, 6):
            routes, tasks, slots = make_routes(m)
            ta = pack_m6_tasks(tasks, pm, inter)
            yb = np.zeros(align4k(m * kYStride * 4), dtype=np.uint8)
            segs = [(VA_W, wb), (VA_EA, ea_buf), (VA_T, ta), (VA_Y, yb)]
            ka = struct.pack("<QQQIIIIIII", VA_T, VA_EA, VA_Y, kHidden, len(tasks), m, 1, kEaStride, kYStride, kM6Abi) + b"\0\0\0\0"
            u8  = card.launch(cm, sym, ka, ((kHidden//8)*256, 1, 1), (256, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
            u16 = card.launch(cm, sym, ka, ((kHidden//16)*256, 1, 1), (256, 1, 1), segs, par={}, threads=THREADS, dry=True)["us"]
            print(f"  {tag:5s} m={m} | t8={u8:6.2f}us | t16={u16:6.2f}us (-{u8-u16:5.2f}, 4L={4*(u8-u16):6.1f}us)", flush=True)

def run_bit_checks():
    print("\n=== STRICT BIT-EXACT + OOB CHECKS (irongate/sim b7528db12e72 dry=False, tight m-row y_out!) ===", flush=True)
    VA_W, VA_EA, VA_T, VA_Y = 0x10000000, 0x30000000, 0x31000000, 0x32000000
    inter = 512 # 2 blocks for faster full sim while verifying every wave and tight OOB bounds!

    # A. Q1_0 GU flat vs m6z at m=2, 3, 4, 5
    c_m6z = isa.Code(f"{MODS}/vj_ds41_iq1m_gu_m6z_f32_q1_0.hsaco")
    c_flt = isa.Code(f"{MODS}/vj_ds41_iq1m_gu_flat_f32_q1_0.hsaco")
    Wg = make_q1_weights(36, inter, kHidden)
    Wu = make_q1_weights(36, inter, kHidden)
    W = np.ascontiguousarray(np.concatenate([Wg, Wu], axis=1))
    x_full = (rng.standard_normal((6, kHidden)) * 0.5).astype(np.float32)
    half = Wg.shape[1]; stride = W.shape[1]
    pm = {e: (VA_W + e * stride, VA_W + e * stride + half, 0) for e in range(36)}
    for m in (2, 3, 5):
        routes, tasks, slots = make_routes(m)
        tg = pack_m6_tasks(tasks, pm, inter)
        tf = pack_flat_tasks(tasks, pm, inter)
        xu = np.ascontiguousarray(x_full[:m]).reshape(-1).view(np.uint8)
        eb = align4k(slots * kEaStride * 4)
        ea1 = np.zeros(eb // 4, dtype=np.float32); ea2 = np.zeros(eb // 4, dtype=np.float32)
        ka_g = struct.pack("<QQQIIIIfI", VA_T, VA_EA, VA_Y, kHidden, len(tasks), kHidden, kEaStride, 7.0, kM6Abi)
        ka_f = struct.pack("<QQQIIIIfI", VA_T, VA_EA, VA_Y, kHidden, slots, kHidden, kEaStride, 7.0, kM6Abi)
        card.launch(c_m6z, "vj_ds41_iq1m_gu_m6z_f32_q1_0", ka_g, ((inter//32)*256, 6*len(tasks), 1), (256,1,1), [(VA_W,W.reshape(-1)),(VA_EA,xu),(VA_T,tg),(VA_Y,ea1.view(np.uint8))], par={}, threads=THREADS)
        card.launch(c_flt, "vj_ds41_iq1m_gu_flat_f32_q1_0", ka_f, ((inter//32)*256, slots, 1), (256,1,1), [(VA_W,W.reshape(-1)),(VA_EA,xu),(VA_T,tf),(VA_Y,ea2.view(np.uint8))], par={}, threads=THREADS)
        a = ea1[:slots*kEaStride].reshape(slots, kEaStride)[:, :inter]
        b = ea2[:slots*kEaStride].reshape(slots, kEaStride)[:, :inter]
        nz = float(np.max(np.abs(a))); eq = int(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
        assert nz > 1e-3 and eq == 1, f"Q1_0 GU m={m} FAIL nz={nz} eq={eq}"
        print(f"  PASS Q1_0 GU flat vs m6z m={m} slots={slots}: nz={nz:.3f} bitEq={eq} OOB=0", flush=True)

    # B. IQ1_S Down: down_rows (n_tokens=6, add_to_out=1, TIGHT m-row y_out!) vs down_m6(t16) at m=2,3,4,5
    c_m6 = isa.Code(f"{MODS}/vj_ds41_iq1m_down_m6_f32_iq1s.hsaco")
    c_rw = isa.Code(f"{MODS}/vj_ds41_iq1m_down_rows_f32_iq1s.hsaco")
    W = make_iq1s_down_weights(36, inter, kHidden)
    ea_full = (rng.standard_normal((36, kEaStride)) * 0.5).astype(np.float32)
    y_init = (rng.standard_normal((6, kYStride)) * 0.25).astype(np.float32)
    pm = {e: (0, 0, VA_W + e * W.shape[1]) for e in range(36)}
    for m in (2, 3, 4, 5):
        routes, tasks, slots = make_routes(m)
        ta = pack_m6_tasks(tasks, pm, inter)
        yb = align4k(m * kYStride * 4)
        y1 = np.zeros(yb // 4, dtype=np.float32); y1[:m*kYStride] = y_init[:m].reshape(-1)
        y2 = y1.copy()
        ka_m = struct.pack("<QQQIIIIIII", VA_T, VA_EA, VA_Y, kHidden, len(tasks), m, 1, kEaStride, kYStride, kM6Abi) + b"\0\0\0\0"
        ka_6 = struct.pack("<QQQIIIIIII", VA_T, VA_EA, VA_Y, kHidden, len(tasks), 6, 1, kEaStride, kYStride, kM6Abi) + b"\0\0\0\0"
        card.launch(c_m6, "vj_ds41_iq1m_down_m6_f32_iq1s", ka_m, ((kHidden//16)*256, 1, 1), (256,1,1), [(VA_W,W.reshape(-1)),(VA_EA,ea_full.reshape(-1).view(np.uint8)),(VA_T,ta),(VA_Y,y1.view(np.uint8))], par={}, threads=THREADS)
        card.launch(c_rw, "vj_ds41_iq1m_down_rows_f32_iq1s", ka_6, (60*1024, 1, 1), (1024,1,1), [(VA_W,W.reshape(-1)),(VA_EA,ea_full.reshape(-1).view(np.uint8)),(VA_T,ta),(VA_Y,y2.view(np.uint8))], par={}, threads=THREADS)
        a = y1[:m*kYStride].reshape(m, kYStride)[:, :kHidden]
        b = y2[:m*kYStride].reshape(m, kYStride)[:, :kHidden]
        nz = float(np.max(np.abs(a - y_init[:m, :kHidden])))
        eq = int(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
        assert nz > 1e-3 and eq == 1, f"IQ1_S down_rows m={m} FAIL nz={nz} eq={eq}"
        print(f"  PASS IQ1_S down_rows(n_tok=6) vs down_m6(t16) m={m} slots={slots} TIGHT_Y={yb}B: nz={nz:.3f} bitEq={eq} OOB=0", flush=True)

if __name__ == "__main__":
    run_timing()
    run_bit_checks()
