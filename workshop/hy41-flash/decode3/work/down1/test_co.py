#!/usr/bin/env python3
"""Test Idea 9 (down_co: ZERO-ATOMIC, ZERO-k.part, coalesced-plane 60/120-group down)
against LIVE down_row1 (down23/21/18) for BITS EQUAL + timing!"""
import os, sys, struct
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa

print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
rng = np.random.default_rng(123)
S = lambda i: 0x100000000000 + i * 0x010000000000

M_REF = '/srv/dev-bulk/builds/hy41/draft2/eng9/mod'
M_SL  = '/srv/dev-bulk/builds/hy41/decode3/down1/mod-sl'
M_CO  = '/srv/dev-bulk/builds/hy41/decode3/down1/co'
BB = {23: 136, 21: 110, 18: 98}

def perm_sg16_fdot2_vec(raw_u16):
    # raw_u16: 16 sign bits for 16 weights (8 pairs: pair k uses bits 2k, 2k+1)
    # pack into u16: bits 0..7 = even weights (7-k), bits 8..15 = odd weights (15-k)
    # so sg0 = ((s & 0xff)<<8) | ((s & 0xff00)<<16) puts pair 0 at bits 15,31, pair 1 at 14,30, ...
    out = np.zeros_like(raw_u16, dtype=np.uint16)
    for k in range(8):
        out |= ((raw_u16 >> (2 * k)) & 1).astype(np.uint16) << (7 - k)
        out |= ((raw_u16 >> (2 * k + 1)) & 1).astype(np.uint16) << (15 - k)
    return out

def pack_row1_expert(raw_e, fmt):
    # Pack raw ggml (1536, 2, bb) into down_row1's pack_exp_unit format
    bb = BB[fmt]
    ub = 2 * bb
    dst = np.zeros((1536, ub), dtype=np.uint8)
    for b in range(2):
        p = raw_e[:, b, :]  # (1536, bb)
        if fmt == 23:
            # q at blk*128 + l*8 (l=0..15): weight 2j low, 2j+1 high
            q = p[:, 8:136].reshape(1536, 8, 16)
            out_q = np.empty((1536, 128), dtype=np.uint8)
            for k in range(128):
                g = k >> 4
                j = k & 15
                idx = 2 * (j & 7)
                h4 = 4 if (j & 8) else 0
                out_q[:, k] = ((q[:, g, idx] >> h4) & 15) | (((q[:, g, idx + 1] >> h4) & 15) << 4)
            dst[:, b*128:(b+1)*128] = out_q
            dst[:, 256 + b*8 : 256 + (b+1)*8] = p[:, 0:8]
        elif fmt == 21:
            # A (4B/lane at blk*64+l*4), B (2B/lane at 128+blk*32+l*2), hdr (14B at 192+blk*14)
            for l in range(16):
                # A: idx0 | ev_sg << 8 | idx1 << 16 | od_sg << 24
                dst[:, b*64 + l*4 + 0] = p[:, 2 + 4*l + 0]
                dst[:, b*64 + l*4 + 2] = p[:, 2 + 4*l + 1]
                s16 = p[:, 74 + 2*l].astype(np.uint16) | (p[:, 75 + 2*l].astype(np.uint16) << 8)
                ev, od = np.zeros(1536, dtype=np.uint8), np.zeros(1536, dtype=np.uint8)
                for k in range(8):
                    ev |= (((s16 >> (2*k)) & 1).astype(np.uint8)) << (7 - k)
                    od |= (((s16 >> (2*k+1)) & 1).astype(np.uint8)) << (7 - k)
                dst[:, b*64 + l*4 + 1] = ev
                dst[:, b*64 + l*4 + 3] = od
                dst[:, 128 + b*32 + l*2 + 0] = p[:, 2 + 4*l + 2]
                dst[:, 128 + b*32 + l*2 + 1] = p[:, 2 + 4*l + 3]
            for g4 in range(4):
                # 3 bytes: qh[2*g4], qh[2*g4+1], sc[g4]
                dst[:, 192 + b*14 + g4*3 + 0] = p[:, 66 + 2*g4]
                dst[:, 192 + b*14 + g4*3 + 1] = p[:, 66 + 2*g4 + 1]
                dst[:, 192 + b*14 + g4*3 + 2] = p[:, 106 + g4]
            dst[:, 192 + b*14 + 12 : 192 + b*14 + 14] = p[:, 0:2]
        elif fmt == 18:
            # A at blk*64+l*4 (qs 4B), B at 128+(blk*16+l)*2 (2B), d at 192+blk*2
            dst[:, b*64:(b+1)*64] = p[:, 2:66]
            for s in range(8):
                aux = np.ascontiguousarray(p[:, 66+4*s:70+4*s]).view(np.uint32).reshape(1536)
                # l=2s gets bits 0..13 + scale[0..1]<<14; l=2s+1 gets bits 14..27 + scale[2..3]<<14
                lo16 = (aux & 0x3fff) | (((aux >> 28) & 3) << 14)
                hi16 = ((aux >> 14) & 0x3fff) | (((aux >> 30) & 3) << 14)
                dst[:, 128 + (b*16 + 2*s)*2 : 128 + (b*16 + 2*s)*2 + 2] = lo16.astype(np.uint16).view(np.uint8).reshape(1536, 2)
                dst[:, 128 + (b*16 + 2*s+1)*2 : 128 + (b*16 + 2*s+1)*2 + 2] = hi16.astype(np.uint16).view(np.uint8).reshape(1536, 2)
            dst[:, 192 + b*2 : 192 + b*2 + 2] = p[:, 0:2]
    return dst.reshape(-1)

def pack_co_expert(raw_e, fmt):
    bb = BB[fmt]
    blk_bytes = 1536 * bb
    dst = np.zeros((2, blk_bytes), dtype=np.uint8)
    for b in range(2):
        p = raw_e[:, b, :]
        d = dst[b]
        if fmt == 23:
            q = p[:, 8:136].reshape(1536, 8, 16)
            q_pairs = np.empty((1536, 16, 8), dtype=np.uint8)
            for l in range(16):
                g = l >> 1
                h4 = 4 if (l & 1) else 0
                for j in range(8):
                    q_pairs[:, l, j] = ((q[:, g, 2*j] >> h4) & 15) | (((q[:, g, 2*j+1] >> h4) & 15) << 4)
            # Plane Q: r*128 + l*4 = q0 (bytes 0..3), r*128 + 64 + l*4 = q1 (bytes 4..7)
            pq = np.empty((1536, 2, 16, 4), dtype=np.uint8)
            pq[:, 0, :, :] = q_pairs[:, :, 0:4]
            pq[:, 1, :, :] = q_pairs[:, :, 4:8]
            d[0:196608] = pq.reshape(-1)
            d[196608:208896] = p[:, 0:8].reshape(-1)
        elif fmt == 21:
            d[0:98304] = p[:, 2:66].reshape(-1)
            s16 = np.ascontiguousarray(p[:, 74:106]).view(np.uint16).reshape(1536, 16)
            d[98304:147456] = perm_sg16_fdot2_vec(s16).view(np.uint8).reshape(-1)
            d[147456:159744] = p[:, 66:74].reshape(-1)
            d[159744:165888] = p[:, 106:110].reshape(-1)
            d[165888:168960] = p[:, 0:2].reshape(-1)
        elif fmt == 18:
            d[0:98304] = p[:, 2:66].reshape(-1)
            d[98304:147456] = p[:, 66:98].reshape(-1)
            d[147456:150528] = p[:, 0:2].reshape(-1)
    return dst.reshape(-1)

def make_qa_from_act(act_f32, wt_f32):
    # Exact bit-matching halves(act * wt) matching down_row1 / gu_s64_sl
    qa = np.zeros(36864, dtype=np.uint8)
    qa_u32 = qa.view(np.uint32)
    for slot in range(16):
        w = np.float32(wt_f32[slot])
        for blk in range(2):
            for half in range(2):
                q = slot * 4 + blk * 2 + half
                base = q * 144
                for l8 in range(8):
                    xs = (act_f32[slot, blk*256 + half*128 + l8*16 : blk*256 + half*128 + (l8+1)*16] * w).astype(np.float32)
                    peak = float(np.max(np.abs(xs)))
                    boost = np.float32(65536.0 if peak < 0.5 else 1.0)
                    restore = np.float32((1.0 / 65536.0) if peak < 0.5 else 1.0)
                    # RTZ f32 -> f16 exact
                    def rtz_f16(v):
                        u = int(np.float32(v).view(np.uint32))
                        sign = (u >> 16) & 0x8000
                        exp = (u >> 23) & 0xff
                        mant = u & 0x7fffff
                        if exp == 0: return sign
                        if exp == 0xff: return sign | 0x7c00 | (1 if mant else 0)
                        e = exp - 127 + 15
                        if e >= 31: return sign | 0x7bff
                        if e <= 0:
                            if e < -10: return sign
                            m = (0x800000 | mant) >> (14 - e)
                            return sign | m
                        return sign | (e << 10) | (mant >> 13)
                    for p in range(8):
                        a, b = np.float32(xs[2*p] * boost), np.float32(xs[2*p+1] * boost)
                        h0, h1 = rtz_f16(a), rtz_f16(b)
                        f0 = np.float16(np.uint16(h0).view(np.float16)).astype(np.float32)
                        f1 = np.float16(np.uint16(h1).view(np.float16)).astype(np.float32)
                        r0 = rtz_f16(np.float32((a - f0) * np.float32(1024.0)))
                        r1 = rtz_f16(np.float32((b - f1) * np.float32(1024.0)))
                        qa_u32[base + l8*8 + p] = h0 | (h1 << 16)
                        qa_u32[base + 64 + l8*8 + p] = r0 | (r1 << 16)
                    qa_u32[base + 128 + l8] = int(restore.view(np.uint32))
    return qa

ids = np.sort(rng.choice(20, 16, replace=False)).astype(np.uint32)
wt = (rng.random(16) * 0.2 + 0.01).astype(np.float32)
wt[3] = np.float32(1e-3)
act = (rng.standard_normal((16, 512)) * 0.5).astype(np.float32)
qa = make_qa_from_act(act, wt)

specs = [
    (23, 23, f'{M_REF}/down23.hsaco', 'vj_hy41_down_row1_iq4xs',   60),
    (21, 11, f'{M_REF}/down21.hsaco', 'vj_hy41_down_row1_iq3s',   120),
    (18,  7, f'{M_REF}/down18.hsaco', 'vj_hy41_down_unit_iq3xxs', 120),
]

totals = {'ref': 0.0}
for cfg in ('g60_a1', 'g120_a1'):
    totals[cfg] = 0.0

for fmt, layers, ref_hsaco, ref_k, ref_gx in specs:
    stride = 1536 * 2 * BB[fmt]
    w_raw = rng.integers(0, 256, (20, 1536, 2, BB[fmt]), dtype=np.uint8)
    w_raw[:, :, :, 0:2] = (rng.standard_normal((20, 1536, 2)) * 0.05).astype(np.float16).view(np.uint8).reshape(20, 1536, 2, 2)
    w_r1 = np.zeros((20, stride), dtype=np.uint8)
    w_co = np.zeros((20, stride), dtype=np.uint8)
    for e in ids:
        w_r1[e] = pack_row1_expert(w_raw[e], fmt)
        w_co[e] = pack_co_expert(w_raw[e], fmt)
    w_r1_f, w_co_f = w_r1.reshape(-1), w_co.reshape(-1)

    # REF down_row1
    out_ref = np.zeros(1536 * 4, dtype=np.uint8)
    q, rem = divmod(1536, ref_gx)
    ka_ref = struct.pack('<5Q4I', S(1), S(2), S(3), S(4), S(5), stride, q, rem, 0x45585031)
    mem_ref = [(S(1), w_r1_f), (S(2), ids.view(np.uint8)), (S(3), wt.view(np.uint8)), (S(4), act.reshape(-1).view(np.uint8)), (S(5), out_ref)]
    r_ref = card.launch(isa.Code(ref_hsaco), ref_k, ka_ref, (ref_gx*512,1,1), (512,1,1), mem_ref, threads=4, dry=False)
    totals['ref'] += layers * r_ref['us']
    print(f'\n=== FMT={fmt} (x{layers}) REF down_row1(gx={ref_gx}): us={r_ref["us"]:5.2f} alu={r_ref["alu"]/1e3:4.0f}k lds={r_ref["lds"]/1e3:5.1f}k dram={r_ref["dram_b"]/1e6:4.2f} l2={r_ref["l2_b"]/1e6:5.2f} l1={r_ref["l1_b"]/1e6:5.2f} ===', flush=True)

    for gx in (60, 120):
        for ah in (1,):
            cfg = f'g{gx}_a{ah}'
            kn = f'vj_hy41_down_co_a{ah}_{fmt}'
            q_c, rem_c = divmod(1536, gx)
            out_co = np.zeros(1536 * 4, dtype=np.uint8)
            ka_co = struct.pack('<4Q4I', S(1), S(2), S(3), S(4), stride, q_c, rem_c, 0x434F3634)
            mem_co = [(S(1), w_co_f), (S(2), ids.view(np.uint8)), (S(3), qa), (S(4), out_co)]
            r_co = card.launch(isa.Code(f'{M_CO}/{kn}.hsaco'), kn, ka_co, (gx*512,1,1), (512,1,1), mem_co, threads=4, dry=False)
            diff = int(np.sum(out_ref.view(np.uint32) != out_co.view(np.uint32)))
            nan = int(np.sum(~np.isfinite(out_co.view(np.float32))))
            totals[cfg] += layers * r_co['us']
            print(f'  {cfg:8s}: us={r_co["us"]:5.2f} ({(r_co["us"]-r_ref["us"])/r_ref["us"]*100:+5.1f}%) diff={diff:4d}/1536 nan={nan} '
                  f'alu={r_co["alu"]/1e3:4.0f}k lds={r_co["lds"]/1e3:5.1f}k dram={r_co["dram_b"]/1e6:4.2f} l2={r_co["l2_b"]/1e6:5.2f} l1={r_co["l1_b"]/1e6:5.2f} '
                  f'ta={r_co["ta"]/1e3:4.0f}k start={r_co["start_us"]:.2f} smem={r_co["stall_mem"]/1e6:4.2f}M slds={r_co["stall_lds"]/1e6:4.2f}M', flush=True)

print('\n=== 41-LAYER WEIGHTED TOTALS (SIMULATED) ===')
for k, v in totals.items():
    print(f'  {k:10s}: {v:6.1f} us/step')
