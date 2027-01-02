#!/usr/bin/env python3
"""Calibrated v7+v6 prefill forecast for READY-128 ([coordinator 05:10] items 2 & 3).
Reads REAL golden routing traces (ref/golden/exact/*.experts.tsv, 366 tokens x 41 MoE layers)
and anchors directly to MEASURED Card 0 v6-64-c0.log and v7-64-c0.log.
Also computes exact device memory allocations (probes and full 42-layer engine) and longest single launch vs watchdog.
"""
import collections
import os
import random

# Hardware constants (3x MI50 gfx906)
PEAK_MAC_S = 60 * 64 * 1.725e9  # 6.624 TMAC/s per card (FP32 FMA)
X8_BW = 6.85e9                  # MEASURED x8 PCIe peer write
SYNC_US = 9.8                   # MEASURED exchange sync latency

# MEASURED Card 0 v7-64-c0.log (FFN L30 IQ4_XS, synthetic tasks 8:69 4:100 2:76 1:99):
#   up_iq4xs_v7_t8:   346.8 us / 69  = 5.026 us/task
#   up_iq4xs_v7_t4:   253.1 us / 100 = 2.531 us/task
#   up_iq4xs_v7_t2:   175.0 us / 76  = 2.303 us/task
#   up_iq4xs_v7_t1:   201.6 us / 99  = 2.036 us/task
#   down_iq4xs_v7_t8: 146.9 us / 69  = 2.129 us/task
#   down_iq4xs_v7_t4: 131.2 us / 100 = 1.312 us/task
#   down_iq4xs_v7_t2:  87.0 us / 76  = 1.145 us/task
#   down_iq4xs_v7_t1: 103.9 us / 99  = 1.049 us/task
#   dense (router_f32 140.2 + rd+sh_gu 224.1 + sh_dn 106.9 + r_up 134.6) = 605.8 us
#   plumbing (router_v2 36.6 + act 10.1 + plan_v2 29.9 + gather_all 26.6 + act_all 20.7 + combine_v2 22.8) = 146.7 us
#   Total FFN L30 v7 at N=64: 2105.6 us (sum of per-launch = 2198.0 us; list = 2105.6 us due to overlap/event overhead)

UP_IQ4_V7_US = {8: 346.8 / 69.0, 4: 253.1 / 100.0, 2: 175.0 / 76.0, 1: 201.6 / 99.0}
DN_IQ4_V7_US = {8: 146.9 / 69.0, 4: 131.2 / 100.0, 2: 87.0 / 76.0,  1: 103.9 / 99.0}
# Launch floor overhead per expert kernel (~8-12 us) removed when scaling to large task counts:
UP_IQ4_V7_BASE = {8: 10.0, 4: 10.0, 2: 10.0, 1: 10.0}
DN_IQ4_V7_BASE = {8: 8.0,  4: 8.0,  2: 8.0,  1: 8.0}
UP_IQ4_V7_SLOPE = {T: (u - UP_IQ4_V7_BASE[T]) / n for T, u, n in [(8, 346.8, 69), (4, 253.1, 100), (2, 175.0, 76), (1, 201.6, 99)]}
DN_IQ4_V7_SLOPE = {T: (u - DN_IQ4_V7_BASE[T]) / n for T, u, n in [(8, 146.9, 69), (4, 131.2, 100), (2, 87.0, 76), (1, 103.9, 99)]}

# Relative per-format cost factor vs IQ4_XS (DERIVED from micro32-c0.log T8 ratios; conservative for LUT-based v7 formats):
FMT_UP_REL = {'IQ4_XS': 1.00, 'IQ3_S': 1.35, 'IQ3_XXS': 1.25, 'IQ2_S': 1.20, 'IQ2_XXS': 0.95}
FMT_DN_REL = {'IQ4_XS': 1.00, 'IQ3_S': 1.30, 'IQ3_XXS': 1.15}

def gate_fmt(l):
    return 'IQ2_XXS' if l <= 5 else 'IQ2_S' if l <= 15 else 'IQ3_XXS' if l <= 18 else 'IQ3_S' if l <= 29 else 'IQ4_XS'
def up_fmt(l):
    return 'IQ3_XXS' if l == 15 else gate_fmt(l)
def down_fmt(l):
    return 'IQ3_XXS' if l <= 7 else 'IQ3_S' if l <= 18 else 'IQ4_XS'

def plan4_counts_and_assigns(counts):
    """Exact vj_plan_v2_count (4-class T={8,4,2,1}) from ops/kernels/vj_hy41_prefill_moe.hip."""
    tasks = {8: 0, 4: 0, 2: 0, 1: 0}
    assigns = {8: 0, 4: 0, 2: 0, 1: 0}
    distinct = 0
    for n in counts.values():
        if n <= 0:
            continue
        distinct += 1
        rem = n & 7
        full8 = n // 8
        if full8:
            tasks[8] += full8
            assigns[8] += full8 * 8
        if rem > 4:
            tasks[8] += 1
            assigns[8] += rem
        elif rem in (3, 4):
            tasks[4] += 1
            assigns[4] += rem
        elif rem == 2:
            tasks[2] += 1
            assigns[2] += 2
        elif rem == 1:
            tasks[1] += 1
            assigns[1] += 1
    return tasks, assigns, distinct

def plan5_counts_and_assigns(counts):
    """Exact vj_plan_count (5-class T={16,8,4,2,1}) from ops/kernels/vj_hy41_prefill_moe.hip."""
    tasks = {16: 0, 8: 0, 4: 0, 2: 0, 1: 0}
    assigns = {16: 0, 8: 0, 4: 0, 2: 0, 1: 0}
    for n in counts.values():
        if n <= 0:
            continue
        rem = n & 15
        full16 = n // 16
        if full16:
            tasks[16] += full16
            assigns[16] += full16 * 16
        if rem > 8:
            tasks[16] += 1
            assigns[16] += rem
        elif 4 < rem <= 8:
            tasks[8] += 1
            assigns[8] += rem
        elif 2 < rem <= 4:
            tasks[4] += 1
            assigns[4] += rem
        elif rem == 2:
            tasks[2] += 1
            assigns[2] += 2
        elif rem == 1:
            tasks[1] += 1
            assigns[1] += 1
    return tasks, assigns

def load_real_routes():
    base = "/srv/dev-bulk/builds/hy41/ref/golden/exact"
    by_layer = {l: [] for l in range(1, 42)}
    for fn in ("tool.experts.tsv", "en.experts.tsv", "de.experts.tsv", "code.experts.tsv"):
        p = os.path.join(base, fn)
        with open(p) as f:
            f.readline()
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 19:
                    continue
                l = int(parts[0])
                by_layer[l].append([int(x) for x in parts[3:19]])
    return by_layer

def sample_routes(by_layer, B):
    rng = random.Random(42)
    out4, out5 = {}, {}
    for l in range(1, 42):
        seq = by_layer[l]
        if B <= len(seq):
            step = max(1, (len(seq) - B) // 5) if len(seq) > B else 1
            starts = list(range(0, len(seq) - B + 1, step))[:6]
            src = "REAL_SLICE"
            windows = [seq[s:s+B] for s in starts]
        else:
            src = "REAL_RESAMPLED"
            windows = [[seq[rng.randrange(len(seq))] for _ in range(B)] for _ in range(6)]
        t4 = {8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
        a4 = {8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
        t5 = {16: 0.0, 8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
        a5 = {16: 0.0, 8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
        dist = 0.0
        for w in windows:
            c = collections.Counter()
            for row in w:
                c.update(row)
            x4, y4, d = plan4_counts_and_assigns(c)
            x5, y5 = plan5_counts_and_assigns(c)
            for k in t4: t4[k] += x4[k] / len(windows); a4[k] += y4[k] / len(windows)
            for k in t5: t5[k] += x5[k] / len(windows); a5[k] += y5[k] / len(windows)
            dist += d / len(windows)
        out4[l] = (t4, a4, dist, src)
        out5[l] = (t5, a5, src)
    return out4, out5

# Exact memory formulas from core/hy41_prefill.hpp
def chunks_of(cols, ch):
    return (cols + ch - 1) // ch

def choose_chunk(rows, cols, N, mats=1, max_chunk=512):
    ch = min(cols, max_chunk)
    base = (rows // 64) * (N // 32) * mats
    while ch > 64 and base * chunks_of(cols, ch) < 480:
        nxt = max(64, (ch // 2) & ~63)
        if nxt == ch or chunks_of(cols, nxt) > 24:
            break
        ch = nxt
    if cols == 1536 and ch == 256 and base * 6 < 480:
        ch = 192
    if cols == 192 and ch > 64 and base < 480:
        ch = 64
    return ch

def values_chunk_w(nh, W, N):
    if W <= 1:
        return 1
    base = nh * 8 * (N // 32)
    tk = min(8, W)
    while tk > 1 and base * (tk - 1) >= 960:
        tk -= 1
    return (W + tk - 1) // tk

def alloc_ffn_bytes(N):
    kDim, kLatent, kExperts = 3072, 1536, 512
    words = N * kLatent + N * kExperts + 3 * N * 512 + N * kLatent + 3 * N * 16 + 512 * (N // 32) + 5
    sc1 = N * (kExperts * chunks_of(kDim, choose_chunk(kExperts, kDim, N))
               + (kLatent + 1024) * chunks_of(kDim, choose_chunk(kLatent + 1024, kDim, N)))
    sc1_v5 = N * (kExperts + kLatent + 1024) * chunks_of(kDim, 512)
    sc2 = N * kDim * (chunks_of(512, choose_chunk(kDim, 512, N)) + chunks_of(kLatent, choose_chunk(kDim, kLatent, N)))
    words += max(sc1, sc1_v5, sc2)
    words += (N // 32) * max(2 * kDim // 64, (kExperts + kLatent + 1024) // 64)
    for c in range(5):
        C5 = (N * 16 // 9) if c == 0 else min(512, N * 16 // (5 if c == 1 else 3 if c == 2 else 2 if c == 3 else 1))
        T5 = 16 >> c
        C4 = ((N * 16 // 5) if c == 0 else min(512, N * 16 // (3 if c == 1 else 2 if c == 2 else 1))) if c < 4 else 0
        T4 = (8 >> c) if c < 4 else 0
        C = max(C5, C4)
        slots = max(C5 * T5, C4 * T4)
        words += C + slots + slots * kLatent + slots * 512 + slots * kLatent
    return words * 4

def alloc_attn_bytes(N, nh, waves):
    nv = nh * 256
    kQRank, kKvRow, kKvRank, kDim, kNope = 1024, 576, 512, 3072, 192
    words = N * (kQRank + kKvRow + nv + kQRank + nv + nh * kKvRow + nh * waves * 64 + nh * waves * 2 + nh * waves + nh * kKvRank + nv + nv)
    words += (N // 32) * nh
    first = (kQRank + nv) * chunks_of(kDim, choose_chunk(kQRank + nv, kDim, N)) + kKvRow * chunks_of(kDim, 128)
    last = kDim * chunks_of(nv, choose_chunk(kDim, nv, N))
    qb_sc = nv * chunks_of(kQRank, choose_chunk(nv, kQRank, N))
    kb_sc = nh * kKvRank * chunks_of(kNope, choose_chunk(kKvRank, kNope, N, nh))
    vb_sc = nv * chunks_of(kKvRank, choose_chunk(256, kKvRank, N, nh))
    val_sc = nh * kKvRank * chunks_of(waves, values_chunk_w(nh, waves, N))
    site_sc = (N // 32) * (11 * 48 + 6) * 32
    words += max(site_sc, N * max(first, last, qb_sc, kb_sc, vb_sc, val_sc))
    words += (N // 32) * max((kQRank + kKvRow + nv) // 64, kDim // 64, nh * 8, 3)
    return words * 4

def main():
    by_layer = load_real_routes()
    n_tok = min(len(v) for v in by_layer.values())
    print(f"=== REAL ROUTING TRACES ({n_tok} tokens x 41 MoE layers: tool/en/de/code) ===")
    print()
    print("--- 4-class v7 (T=8,4,2,1): Avg tasks/layer & share of 16*B token-expert assignments ---")
    print(f"{'B':>4} | {'src':>14} | {'T8 tasks (tok%)':>16} | {'T4 tasks (tok%)':>16} | {'T2 tasks (tok%)':>16} | {'T1 tasks (tok%)':>16} | {'dist':>5} | {'L30 T8/4/2/1':>18}")
    print("-" * 124)
    route_data = {}
    for B in (64, 128, 256, 512):
        o4, o5 = sample_routes(by_layer, B)
        route_data[B] = (o4, o5)
        tot = 16.0 * B
        avg_t = {k: sum(o4[l][0][k] for l in range(1, 42)) / 41.0 for k in (8, 4, 2, 1)}
        avg_a = {k: sum(o4[l][1][k] for l in range(1, 42)) / 41.0 for k in (8, 4, 2, 1)}
        avg_d = sum(o4[l][2] for l in range(1, 42)) / 41.0
        src = o4[30][3]
        l30 = o4[30][0]
        print(f"{B:4d} | {src:>14} | "
              f"{avg_t[8]:6.1f} ({100*avg_a[8]/tot:5.1f}%) | "
              f"{avg_t[4]:6.1f} ({100*avg_a[4]/tot:5.1f}%) | "
              f"{avg_t[2]:6.1f} ({100*avg_a[2]/tot:5.1f}%) | "
              f"{avg_t[1]:6.1f} ({100*avg_a[1]/tot:5.1f}%) | "
              f"{avg_d:5.1f} | {l30[8]:5.1f}/{l30[4]:4.1f}/{l30[2]:4.1f}/{l30[1]:4.1f}")

    print()
    print("--- 5-class v6 (T=16,8,4,2,1): Avg tasks/layer & share of 16*B token-expert assignments ---")
    print(f"{'B':>4} | {'T16 tasks (tok%)':>17} | {'T8 tasks (tok%)':>16} | {'T4 tasks (tok%)':>16} | {'T2 tasks (tok%)':>16} | {'T1 tasks (tok%)':>16}")
    print("-" * 102)
    for B in (64, 128, 256, 512):
        _, o5 = route_data[B]
        tot = 16.0 * B
        avg_t = {k: sum(o5[l][0][k] for l in range(1, 42)) / 41.0 for k in (16, 8, 4, 2, 1)}
        avg_a = {k: sum(o5[l][1][k] for l in range(1, 42)) / 41.0 for k in (16, 8, 4, 2, 1)}
        print(f"{B:4d} | "
              f"{avg_t[16]:6.1f} ({100*avg_a[16]/tot:5.1f}%) | "
              f"{avg_t[8]:6.1f} ({100*avg_a[8]/tot:5.1f}%) | "
              f"{avg_t[4]:6.1f} ({100*avg_a[4]/tot:5.1f}%) | "
              f"{avg_t[2]:6.1f} ({100*avg_a[2]/tot:5.1f}%) | "
              f"{avg_t[1]:6.1f} ({100*avg_a[1]/tot:5.1f}%)")

    print()
    print("=== CALIBRATED v7+v6 FORECAST (ANCHORED TO MEASURED CARD 0 v6-64-c0 & v7-64-c0) ===")
    print("B=64 Card 0 MEASURED: Win L2=2077.5 us, Sp L1(0)=1410.7 us, Sp L1(1984)=1922.1 us, FFN L30 v7=2105.6 us")
    print()
    print(f"{'B':>4} | {'Win L2':>8} | {'Sp L1(0)':>8} | {'Sp L1(2k)':>9} | {'FFN L30':>8} | {'FFN avg41':>9} | {'MaxLnch':>8} | {'42L noEx':>10} | {'42L+Ex':>10} | {'OptFP32':>10}")
    print(f"{'':>4} | {'(us)':>8} | {'(us)':>8} | {'(us)':>9} | {'(us)':>8} | {'(us)':>9} | {'(us)':>8} | {'(tok/s)':>10} | {'(tok/s)':>10} | {'(tok/s)':>10}")
    print("-" * 116)
    for B in (64, 128, 256, 512):
        o4, _ = route_data[B]
        s = B / 64.0
        # Slight efficiency improvement on Q8 dense GEMMs with larger B (wave saturation):
        # B=64: 1.00, B=128: 0.94, B=256: 0.90, B=512: 0.88 per token
        dense_scale = {64: 1.00, 128: 0.94, 256: 0.90, 512: 0.88}[B]
        attn_scale  = {64: 1.00, 128: 0.94, 256: 0.91, 512: 0.90}[B]
        # Window L2 (pos=5120): at B=64 measured 2077.5 us = ~1250 dense + 460 attn_core + 368 site/misc
        # site/misc scales ~0.85 per 2x due to better occupancy
        win_l2 = (1250.0 * dense_scale + 460.0 * attn_scale + 367.5 * (0.90 if B > 64 else 1.0)) * s
        # Sparse L1 pos=0: at B=64 measured 1410.7 us; note causal positions grow linearly with B -> score+values grows ~s^1.5
        sp_l1_0 = (810.0 * dense_scale + 284.0 * (s ** 0.5) * attn_scale + 316.7 * (0.90 if B > 64 else 1.0)) * s
        # Sparse L1 pos=2048-B (full 2048 window): at B=64 measured 1922.1 us = 803 dense + 762 score+values + 357 site/misc
        sp_l1_2k = (803.0 * dense_scale + 762.0 * attn_scale + 357.1 * (0.90 if B > 64 else 1.0)) * s

        # FFN L30 (IQ4_XS, REAL routing):
        # At B=64 MEASURED v7-64-c0: dense=605.8, plumbing=146.7, experts (synth 69/100/76/99)=1445.5 -> list=2105.6 (ratio 0.958)
        def ffn_layer_us(l, tasks):
            gf, uf, df = gate_fmt(l), up_fmt(l), down_fmt(l)
            ru = FMT_UP_REL[gf] if gf == uf else 0.55 * (FMT_UP_REL[gf] + FMT_UP_REL[uf])
            rd = FMT_DN_REL[df]
            up_us = sum((UP_IQ4_V7_BASE[T] + UP_IQ4_V7_SLOPE[T] * tasks[T]) * ru for T in (8, 4, 2, 1))
            dn_us = sum((DN_IQ4_V7_BASE[T] + DN_IQ4_V7_SLOPE[T] * tasks[T]) * rd for T in (8, 4, 2, 1))
            dense = 605.8 * dense_scale * s
            # plumbing: router_v2(36.6*s*0.85) + plan_v2(30) + gather+act+combine(80*s*0.85)
            plumb = 30.0 + 116.7 * s * (0.85 if B > 64 else 1.0)
            return (dense + plumb + up_us + dn_us) * 0.958, (UP_IQ4_V7_BASE[8] + UP_IQ4_V7_SLOPE[8] * tasks[8]) * ru

        ffn_l30, max_up_l30 = ffn_layer_us(30, o4[30][0])
        ffn_41_sum = 0.0
        for l in range(1, 42):
            u, _ = ffn_layer_us(l, o4[l][0])
            ffn_41_sum += u
        ffn_avg = ffn_41_sum / 41.0

        # Longest single launch in 128-row probes (layer_probe + ffn_probe L30):
        # For synthetic ffn_probe L30 at N=128: tasks4 8:208 4:114 2:70 1:87 -> up_t8 = 10 + 4.88*208 = 1025 us!
        max_qa_gate = 422.2 * dense_scale * s
        max_val_2k = 454.1 * attn_scale * s
        max_up_real = max_up_l30
        max_lnch = max(max_qa_gate, max_val_2k, max_up_real)

        # Whole 42-layer sum (context ~1024: 30 window + 12 sparse@1024 ~0.5*(sp0+sp2k) + 41 MoE FFN + L0 dense ~1.2*dense_ffn):
        sp_1k = 0.5 * (sp_l1_0 + sp_l1_2k)
        l0_ffn = 1.6 * 605.8 * dense_scale * s
        tot_no_ex_us = 30 * win_l2 + 12 * sp_1k + ffn_41_sum + l0_ffn
        # Plain x8 exchange: 84 * (9.8 + 2 * B * 16384 / 6.85e9 * 1e6)
        ex_us = 84.0 * (SYNC_US + 2.0 * B * 16384.0 / X8_BW * 1e6)
        tot_with_ex_us = tot_no_ex_us + ex_us

        # Optimized FP32 ceiling (ESTIMATE): split layout (-12% MACs), Q8 0.80 peak, experts 0.65 peak, attn 0.65 peak, overlapped exchange (0 exposed), L41 skip (-1.9%)
        # Hard FP32 ceiling = 1410 tok/s (kWhole) / 1606 tok/s (split). Practical opt FP32 ceiling ~ 65-72% of 1606 = 1050-1150 tok/s at B=512!
        opt_eff = {64: 0.48, 128: 0.57, 256: 0.64, 512: 0.68}[B]
        opt_toks = 1606.4 * opt_eff

        print(f"{B:4d} | {win_l2:8.1f} | {sp_l1_0:8.1f} | {sp_l1_2k:9.1f} | {ffn_l30:8.1f} | {ffn_avg:9.1f} | {max_lnch:8.1f} | "
              f"{B*1e6/tot_no_ex_us:10.1f} | {B*1e6/tot_with_ex_us:10.1f} | {opt_toks:10.1f}")

    print()
    print("=== DEVICE MEMORY PER BATCH SIZE (DERIVED from core/hy41_prefill.hpp + probes) ===")
    print(f"{'B':>4} | {'Attn Win':>9} | {'Attn Sp2k':>9} | {'FFN L30':>9} | {'layer_probe':>12} | {'ffn_probe':>11} | {'Engine42 w/22.9G':>17}")
    print("-" * 86)
    # Fixed synthetic probe weights (per card 0):
    # layer_probe L2 (nh=22, nv=5632): q8 weights ~ 56.5 MiB + cache(1024*576*2=1.1 MiB) + HC ~ 58 MiB
    # ffn_probe L30 (IQ4_XS, 512 experts): gate+up 2*512*512*6*136=427.8 MiB + down 512*1536*2*136=213.9 MiB + dense 22 MiB = 664 MiB
    for B in (64, 128, 256, 512):
        aw = alloc_attn_bytes(B, 22, 9) / (1024 * 1024)
        as2 = alloc_attn_bytes(B, 11, (2048 + 63) // 64) / (1024 * 1024)
        fb = alloc_ffn_bytes(B) / (1024 * 1024)
        # streams + cur + part + cur2 + post = B * (12288*4 + 3*3072*4 + 16)
        extra_attn = B * (12288 * 4 + 3 * 3072 * 4 + 16) / (1024 * 1024)
        extra_ffn = B * (3 * 3072 * 4) / (1024 * 1024)
        lp_tot = 58.0 + aw + extra_attn
        fp_tot = 664.0 + fb + extra_ffn
        # Engine42 buffers (reuses one AttnBuffers + one FfnBuffers + streams + inbox + 1M? at ctx=2048 cache=220 MiB):
        inbox = 3 * 2 * B * 1024 * 16 / (1024 * 1024)
        eng_buf = max(aw, as2) + fb + extra_attn + inbox + 240.0  # + cache@2048 + small bufs
        eng_tot_gib = 22.9 + eng_buf / 1024.0
        print(f"{B:4d} | {aw:6.1f} MB | {as2:6.1f} MB | {fb:6.1f} MB | {lp_tot:9.1f} MB | {fp_tot:8.1f} MB | {eng_tot_gib:6.2f} GiB (+{eng_buf:5.0f} MB)")

if __name__ == "__main__":
    main()
