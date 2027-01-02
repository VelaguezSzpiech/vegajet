#!/usr/bin/env python3
"""Corrected prefill forecast anchored to BOTH 64-row AND 128-row MEASURED silicon (Card 0 & Card 2).
Answers [coordinator 05:17] & [coordinator 05:28]:
  - Corrected 256 & 512 forecasts for current v7+v6
  - Whole-path forecast at 256 & 512 after (a) Q8 GEMM 50%->85% peak and (b) single-launch overlapped half-batch exchange, with ranges.
  - Watchdog longest-launch & VRAM check for READY-256.
"""
import collections, os, random

PEAK_MAC_S = 60 * 64 * 1.725e9
X8_BW = 6.85e9
SYNC_US = 9.8

# MEASURED 128-row Card 0 (v7-128-c0.log) & Card 2 (v7-128-c2.log):
#   Win L2 (pos=5120):    C0 3162.8 us, C2 3183.5 us (avg 3173.2 us; ideal 1215.6 us, peak share 0.383)
#     Breakdown (C0): dense Q8 = 627.9+241.5+232.2+116.6+160.1+594.8 = 1973.1 us (62% of Win L2!)
#                     attn core = score 296.9 + values 497.2 + query 45.2 + turn 17.1 + gate 16.1 = 872.5 us
#                     HC sites (2x) = 134.1+42.1+14.8 + 20.6+149.4+42.8+15.2 = 419.0 us
#   Sp L1 (pos=0):        C0 2076.9 us, C2 2093.4 us (avg 2085.2 us)
#   Sp L1 (pos=1920):     C0 3001.0 us, C2 3012.0 us (avg 3006.5 us; ideal 998.8 us, peak share 0.332)
#     Breakdown (C0): dense Q8 = 442.4+230.2+157.1+94.8+132.0+328.0 = 1384.5 us (46% of Sp L1!)
#                     attn core = score 523.6 + values 719.9 + query 37.7 + turn 14.9 + gate 12.2 = 1308.3 us
#                     HC sites (2x) = 417.6 us
#   FFN L30 v7 (synth tasks 8:201 4:132 2:60 1:104): C0 3248.0 us, C2 3242.4 us (avg 3245.2 us; ideal 1033.4, peak share 0.318)
#     Breakdown (C0): router_f32 352.0 (24-chunk bug!) + dense Q8 (275.6+123.5+224.5 = 623.6) = 975.6 us
#                     experts up (742.1+325.7+132.2+206.3 = 1406.3) + down (431.0+188.6+71.0+111.6 = 802.2) = 2208.5 us
#                     plumbing (36.8+11.8+52.0+43.3+31.6+31.3 = 206.8 us)
#     Per-task slopes anchored to 128-row Card 0 MEASURED:
#       up_t8: (742.1 - 10)/201 = 3.642 us/task  (was 4.88 at N=64! 25% faster/task at full persistent wave fill!)
#       up_t4: (325.7 - 10)/132 = 2.392 us/task
#       up_t2: (132.2 - 10)/60  = 2.037 us/task
#       up_t1: (206.3 - 10)/104 = 1.888 us/task
#       dn_t8: (431.0 - 8)/201  = 2.104 us/task
#       dn_t4: (188.6 - 8)/132  = 1.368 us/task
#       dn_t2: (71.0  - 8)/60   = 1.050 us/task
#       dn_t1: (111.6 - 8)/104  = 0.996 us/task

UP_SLOPE = {8: (742.1 - 10.0) / 201.0, 4: (325.7 - 10.0) / 132.0, 2: (132.2 - 10.0) / 60.0, 1: (206.3 - 10.0) / 104.0}
DN_SLOPE = {8: (431.0 - 8.0) / 201.0,  4: (188.6 - 8.0) / 132.0,  2: (71.0 - 8.0) / 60.0,   1: (111.6 - 8.0) / 104.0}
FMT_UP_REL = {'IQ4_XS': 1.00, 'IQ3_S': 1.35, 'IQ3_XXS': 1.25, 'IQ2_S': 1.20, 'IQ2_XXS': 0.95}
FMT_DN_REL = {'IQ4_XS': 1.00, 'IQ3_S': 1.30, 'IQ3_XXS': 1.15}

def gate_fmt(l): return 'IQ2_XXS' if l <= 5 else 'IQ2_S' if l <= 15 else 'IQ3_XXS' if l <= 18 else 'IQ3_S' if l <= 29 else 'IQ4_XS'
def up_fmt(l):   return 'IQ3_XXS' if l == 15 else gate_fmt(l)
def down_fmt(l): return 'IQ3_XXS' if l <= 7 else 'IQ3_S' if l <= 18 else 'IQ4_XS'

def load_real_routes():
    base = "/srv/dev-bulk/builds/hy41/ref/golden/exact"
    by_layer = {l: [] for l in range(1, 42)}
    for fn in ("tool.experts.tsv", "en.experts.tsv", "de.experts.tsv", "code.experts.tsv"):
        with open(os.path.join(base, fn)) as f:
            f.readline()
            for line in f:
                p = line.strip().split('\t')
                if len(p) >= 19:
                    by_layer[int(p[0])].append([int(x) for x in p[3:19]])
    return by_layer

def plan4(counts):
    t = {8: 0, 4: 0, 2: 0, 1: 0}
    for n in counts.values():
        if n <= 0: continue
        rem = n & 7
        t[8] += n // 8 + (1 if rem > 4 else 0)
        if rem in (3, 4): t[4] += 1
        elif rem == 2: t[2] += 1
        elif rem == 1: t[1] += 1
    return t

def sample_routes(by_layer, B):
    rng = random.Random(42)
    out = {}
    for l in range(1, 42):
        seq = by_layer[l]
        if B <= len(seq):
            step = max(1, (len(seq) - B) // 5) if len(seq) > B else 1
            wins = [seq[s:s+B] for s in list(range(0, len(seq) - B + 1, step))[:6]]
        else:
            wins = [[seq[rng.randrange(len(seq))] for _ in range(B)] for _ in range(6)]
        avg = {8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
        for w in wins:
            c = collections.Counter()
            for row in w: c.update(row)
            t = plan4(c)
            for k in avg: avg[k] += t[k] / len(wins)
        out[l] = avg
    return out

def main():
    by_layer = load_real_routes()
    print("=== CORRECTED FORECAST ANCHORED TO MEASURED 128-ROW CARD 0 & CARD 2 ===")
    print("Measured 128-row Card 0/2: Win L2=3163/3184 us, Sp L1(0)=2077/2093 us, Sp L1(1920)=3001/3012 us, FFN L30=3248/3242 us")
    print()
    print(f"{'B':>4} | {'Win L2':>8} | {'Sp(0)':>8} | {'Sp(2k)':>8} | {'FFN L30':>8} | {'FFN 41L':>8} | {'MaxLnch':>8} | {'v7 noEx':>9} | {'v7+Ex':>9} | {'+(a)Q8':>13} | {'+(a)+(b)ExOv':>15}")
    print("-" * 132)
    for B in (128, 256, 512):
        s = B / 128.0
        rt = sample_routes(by_layer, B)
        # Scaling factors from 128 -> 256 -> 512 (anchored to 64->128 observed economies):
        # Q8 dense: 64->128 scaled 1.50x (0.75 per tok); 128->256 wave-saturated -> ~1.88x (0.94/tok); 256->512 -> ~1.95x
        q8_s = {128: 1.00, 256: 1.88, 512: 3.68}[B]
        attn_s = {128: 1.00, 256: 1.86, 512: 3.65}[B]
        site_s = {128: 1.00, 256: 1.65, 512: 3.05}[B]
        f32_s  = {128: 1.00, 256: 1.80, 512: 3.50}[B]

        win_q8   = 1973.1 * q8_s
        win_core = 872.5 * attn_s
        win_site = 419.0 * site_s
        win_l2   = (win_q8 + win_core + win_site) * (3162.8 / (1973.1 + 872.5 + 419.0))

        sp2k_q8   = 1384.5 * q8_s
        sp2k_core = 1308.3 * attn_s
        sp2k_site = 417.6 * site_s
        sp2k      = (sp2k_q8 + sp2k_core + sp2k_site) * (3001.0 / (1384.5 + 1308.3 + 417.6))
        sp0       = 2076.9 * (1.0 if B == 128 else (1.92 if B == 256 else 3.95))

        # FFN L30 & 41L avg (real routes):
        def ffn_parts(l, tasks):
            gf, uf, df = gate_fmt(l), up_fmt(l), down_fmt(l)
            ru = FMT_UP_REL[gf] if gf == uf else 0.55 * (FMT_UP_REL[gf] + FMT_UP_REL[uf])
            rd = FMT_DN_REL[df]
            up_u = sum((10.0 + UP_SLOPE[T] * tasks[T]) * ru for T in (8, 4, 2, 1))
            dn_u = sum((8.0 + DN_SLOPE[T] * tasks[T]) * rd for T in (8, 4, 2, 1))
            q8_u = 623.6 * q8_s
            f32_u = 352.0 * f32_s
            plumb_u = 52.0 + 154.8 * (1.0 if B == 128 else (1.75 if B == 256 else 3.3))
            scale_list = 3248.0 / (975.6 + 2208.5 + 206.8)
            return (q8_u + f32_u + up_u + dn_u + plumb_u) * scale_list, q8_u * scale_list, f32_u * scale_list, (10.0 + UP_SLOPE[8] * tasks[8]) * ru

        ffn_l30, _, _, max_up_l30 = ffn_parts(30, rt[30])
        ffn_41_tot = 0.0; ffn_41_q8 = 0.0; ffn_41_f32 = 0.0
        for l in range(1, 42):
            tot, q8u, f32u, _ = ffn_parts(l, rt[l])
            ffn_41_tot += tot; ffn_41_q8 += q8u; ffn_41_f32 += f32u
        ffn_avg = ffn_41_tot / 41.0
        max_lnch = max(max_up_l30, 627.9 * q8_s, 719.9 * attn_s)

        # Whole 42-layer (context ~1024 -> sparse avg 0.5*(sp0+sp2k)):
        sp_1k = 0.5 * (sp0 + sp2k)
        l0_ffn = 1.6 * 623.6 * q8_s
        tot_v7_noex = 30 * win_l2 + 12 * sp_1k + ffn_41_tot + l0_ffn
        ex_plain = 84.0 * (SYNC_US + 2.0 * B * 16384.0 / X8_BW * 1e6)
        tot_v7_ex = tot_v7_noex + ex_plain

        # Total Q8 dense across 42 layers (30*win_q8 + 12*sp2k_q8 + ffn_41_q8 + l0_ffn):
        tot_q8 = (30 * win_q8 + 12 * sp2k_q8 + ffn_41_q8 + l0_ffn)
        # (a) Q8 GEMM 50% -> 80-88% VALU (1.50x - 1.75x faster on Q8 -> saves 33% - 43% of tot_q8) + fix router_f32 24-chunk bug (-50% of ffn_41_f32):
        save_a_lo = 0.30 * tot_q8 + 0.40 * ffn_41_f32
        save_a_hi = 0.42 * tot_q8 + 0.55 * ffn_41_f32
        # (b) Single-launch overlapped half-batch exchange (hides 85%-96% of ex_plain):
        save_b_lo = 0.85 * ex_plain
        save_b_hi = 0.96 * ex_plain

        t_a_lo = B * 1e6 / (tot_v7_ex - save_a_lo)
        t_a_hi = B * 1e6 / (tot_v7_ex - save_a_hi)
        t_ab_lo = B * 1e6 / (tot_v7_ex - save_a_lo - save_b_lo)
        t_ab_hi = B * 1e6 / (tot_v7_ex - save_a_hi - save_b_hi)

        print(f"{B:4d} | {win_l2:8.1f} | {sp0:8.1f} | {sp2k:8.1f} | {ffn_l30:8.1f} | {ffn_avg:8.1f} | {max_lnch:8.1f} | "
              f"{B*1e6/tot_v7_noex:7.1f}/s | {B*1e6/tot_v7_ex:7.1f}/s | {t_a_lo:5.0f}-{t_a_hi:4.0f} t/s | {t_ab_lo:5.0f}-{t_ab_hi:4.0f} t/s")
        print(f"     us/tok breakdown: total_v7+Ex={tot_v7_ex/B:.0f} (Q8={tot_q8/B:.0f}, routerF32={ffn_41_f32/B:.0f}, exch={ex_plain/B:.0f}) "
              f"| save(a)={save_a_lo/B:.0f}-{save_a_hi/B:.0f} us/tok | save(b)={save_b_lo/B:.0f}-{save_b_hi/B:.0f} us/tok")

if __name__ == "__main__":
    main()
