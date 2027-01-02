#!/usr/bin/env python3
"""Prefill whole-path row-count forecast from MEASURED prefill kernel logs (micro32-c0/c2b)
and REAL exact expert routes (ref/golden/exact/*.experts.tsv).
Labels every number MEASURED, DERIVED, or ESTIMATE.
"""
import collections
import glob
import math
import os
import sys

# Hardware constants (3x MI50 gfx906, MEASURED/spec)
CU = 60
CLK = 1.725e9
PEAK_MAC_S = CU * 64 * CLK        # 6.624 TMAC/s per card (FP32 FMA)
HBM_BW = 840e9                    # MEASURED HBM2 streaming ceiling per card
HBM_RAND_EFF = 455e9              # ESTIMATE from TRIALS.md v5 whole-block hypothesis (940 us for 427.8 MB)
X8_BW = 6.85e9                    # MEASURED x8 PCIe peer write bandwidth (MEASURED_LESSONS.md)
SYNC_US = 9.8                     # MEASURED exchange sync latency (iron-rule)
LAUNCH_US = 2.98                  # DERIVED median launch overhead with VJ_VRAM_KERNARG=1 (iron-rule)

# MEASURED v3 kernel timings on card 0 (prefill/work/cards/micro32-c0.log, 32 tokens)
# Q8 GEMM split-512 measured shares of FP32 peak:
#   7168x3072: 213.6 us (0.498), 61440x3072 (r1t32): 1574.2 us (0.579),
#   5632x1024 (split 512): 145.8 us (0.191; split 256: 101.3 us, 0.275),
#   3072x5632 (split 512): 197.1 us (0.424).
Q8_MEASURED_EFF_32 = 0.48         # DERIVED weighted average at B=32 from micro32-c0.log
Q8_MEASURED_EFF_LARGE = 0.579     # MEASURED 61440x3072 Q8 efficiency (micro32-c0.log)

# MEASURED v3 expert timings (us for 512/T tasks in micro32-c0.log -> us per task)
V3_GU_US_PER_TASK = {
    'IQ4_XS':  {16: 387.5/32, 8: 299.2/64, 4: 452.7/128, 2: 1190.2/256, 1: 2489.3/512},
    'IQ3_S':   {16: 684.7/32, 8: 590.2/64, 4: 1128.7/128, 2: 2270.7/256, 1: 4591.7/512},
    'IQ3_XXS': {16: 422.8/32, 8: 533.4/64, 4: 822.5/128, 2: 1869.2/256, 1: 3886.5/512},
    'IQ2_S':   {16: 442.3/32, 8: 483.7/64, 4: 885.9/128, 2: 1747.9/256, 1: 3497.8/512},
    'IQ2_XXS': {16: 417.6/32, 8: 335.8/64, 4: 412.6/128, 2: 908.2/256,  1: 2074.7/512},
}
V3_DN_US_PER_TASK = {
    'IQ4_XS':  {16: 126.4/32, 8: 180.7/64, 4: 292.0/128, 2: 612.3/256,  1: 1225.0/512},
    'IQ3_S':   {16: 159.5/32, 8: 317.2/64, 4: 559.7/128, 2: 1101.6/256, 1: 2163.0/512},
    'IQ3_XXS': {16: 138.3/32, 8: 241.2/64, 4: 496.3/128, 2: 934.3/256,  1: 1833.4/512},
}
BLOCK_BYTES = {'IQ4_XS': 136, 'IQ3_S': 110, 'IQ3_XXS': 98, 'IQ2_S': 82, 'IQ2_XXS': 66}

# Layer format map (exact from core/hy41_layout.hpp)
def gate_fmt(l):
    return 'IQ2_XXS' if l <= 5 else 'IQ2_S' if l <= 15 else 'IQ3_XXS' if l <= 18 else 'IQ3_S' if l <= 29 else 'IQ4_XS'
def up_fmt(l):
    return 'IQ3_XXS' if l == 15 else gate_fmt(l)
def down_fmt(l):
    return 'IQ3_XXS' if l <= 7 else 'IQ3_S' if l <= 18 else 'IQ4_XS'

# v5 whole-block ESTIMATE per task: max(compute/unpack from T16/T8 scaled, whole-block read bytes / 455 GB/s)
def v5_gu_us(fmt, T):
    # Gate+Up per card: 2 * 512 rows * 6 blocks * block_bytes
    bytes_task = 2 * 512 * 6 * BLOCK_BYTES[fmt]
    mem_us = bytes_task / HBM_RAND_EFF * 1e6
    # Compute/unpack scales linearly with T down from measured T16/T8
    comp_us = V3_GU_US_PER_TASK[fmt][16] * (T / 16.0) if T == 16 else min(V3_GU_US_PER_TASK[fmt][T], max(mem_us, V3_GU_US_PER_TASK[fmt][16] * (T + 4.0) / 20.0))
    return max(mem_us, comp_us)

def v5_dn_us(fmt, T):
    bytes_task = 1536 * 2 * BLOCK_BYTES[fmt]
    mem_us = bytes_task / HBM_RAND_EFF * 1e6
    comp_us = V3_DN_US_PER_TASK[fmt][16] * (T / 16.0) if T == 16 else min(V3_DN_US_PER_TASK[fmt][T], max(mem_us, V3_DN_US_PER_TASK[fmt][16] * (T + 4.0) / 20.0))
    return max(mem_us, comp_us)

def plan_counts(counts):
    """Exact vj_plan_count rules from ops/kernels/vj_hy41_prefill_moe.hip."""
    tasks = {16: 0, 8: 0, 4: 0, 2: 0, 1: 0}
    distinct = 0
    for n in counts.values():
        if n <= 0:
            continue
        distinct += 1
        r = n & 15
        tasks[16] += (n // 16) + (1 if r > 8 else 0)
        if 4 < r <= 8: tasks[8] += 1
        elif 2 < r <= 4: tasks[4] += 1
        elif r == 2: tasks[2] += 1
        elif r == 1: tasks[1] += 1
    return tasks, distinct

def load_real_routes():
    base = "/srv/dev-bulk/builds/hy41/ref/golden/exact"
    by_layer = {l: [] for l in range(1, 42)}
    for fn in ("tool.experts.tsv", "en.experts.tsv", "de.experts.tsv", "code.experts.tsv"):
        p = os.path.join(base, fn)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            hdr = f.readline()
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 19:
                    continue
                l = int(parts[0])
                ids = [int(x) for x in parts[3:19]]
                by_layer[l].append(ids)
    return by_layer

def route_tasks_for_batch(by_layer, B):
    """For B <= available real tokens: take real consecutive slices; for larger B: tile real tokens with empirical distribution."""
    n_avail = min(len(by_layer[l]) for l in range(1, 42))
    out = {}
    import random
    rng = random.Random(42)
    for l in range(1, 42):
        seq = by_layer[l]
        if B <= len(seq):
            # Average over up to 4 windows
            step = max(1, (len(seq) - B) // 3) if len(seq) > B else 1
            starts = list(range(0, len(seq) - B + 1, step))[:4]
            avg = {16: 0.0, 8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
            dsum = 0.0
            for s in starts:
                c = collections.Counter()
                for row in seq[s:s+B]:
                    c.update(row)
                t, d = plan_counts(c)
                for k in avg: avg[k] += t[k] / len(starts)
                dsum += d / len(starts)
            out[l] = (avg, dsum, "REAL_SLICE")
        else:
            # Bootstrap tokens from real empirical routes of this layer (preserves real per-layer popularity!)
            avg = {16: 0.0, 8: 0.0, 4: 0.0, 2: 0.0, 1: 0.0}
            dsum = 0.0
            trials = 4
            for _ in range(trials):
                c = collections.Counter()
                for _ in range(B):
                    c.update(seq[rng.randrange(len(seq))])
                t, d = plan_counts(c)
                for k in avg: avg[k] += t[k] / trials
                dsum += d / trials
            out[l] = (avg, dsum, "REAL_RESAMPLED")
    return out, n_avail

def main():
    by_layer = load_real_routes()
    n_avail = min(len(by_layer[l]) for l in range(1, 42))
    print(f"Loaded REAL expert traces from ref/golden/exact/*.experts.tsv: {n_avail} tokens x 41 MoE layers")

    # Per-token MACs on busiest card (card 0: 22 window heads, 11 sparse heads, 512 inter share, 4608 dense share)
    # 1. Dense split Q8 (per card 0):
    #    30 window: gate 5632*3072 + out 3072*5632 + q_b 5632*1024 + k_b 22*512*192 + v_b 5632*512
    #    12 sparse: gate 2816*3072 + out 3072*2816 + q_b 2816*1024 + k_b 11*512*192 + v_b 2816*512
    #    41 MoE shared: 3 * 512 * 3072; layer 0 dense: 3 * 4608 * 3072
    mac_dense_split_c0 = (
        30 * (2 * 5632 * 3072 + 5632 * 1024 + 22 * 512 * 192 + 5632 * 512)
        + 12 * (2 * 2816 * 3072 + 2816 * 1024 + 11 * 512 * 192 + 2816 * 512)
        + 41 * (3 * 512 * 3072)
        + 3 * 4608 * 3072
    )
    # 2. Dense repeated Q8 on every card (kWhole):
    #    42 * (q_a 1024*3072 + kv_a 576*3072) + 12 * (ix_k 128*3072) + 41 * (routed_down 1536*3072 + routed_up 3072*1536) + 4 * (engram_kv 15360*1536)
    mac_dense_rep = (
        42 * (1024 + 576) * 3072
        + 12 * (128 * 3072)
        + 41 * (2 * 1536 * 3072)
        + 4 * (15360 * 1536)
    )
    # 3. F32/BF16 router + HC + index compressor (per card):
    mac_f32 = 41 * (512 * 3072) + 42 * (2 * 8 * 12288) + 12 * (2 * 128 * 128)
    # 4. Attention score + values (context = 1024: window sees 512, sparse sees 1024 avg -> 512 causal at 0..1024, or 1024 at steady context 1024):
    #    Card 0: 30 * 22 * 512 * (576 + 512) + 12 * 11 * 1024 * (576 + 512)
    mac_attn_1024 = 30 * 22 * 512 * 1088 + 12 * 11 * 1024 * 1088
    # 5. Routed experts (per card 0): 41 * 16 * 3 * 512 * 1536
    mac_experts_c0 = 41 * 16 * 3 * 512 * 1536

    tot_mac_c0 = mac_dense_split_c0 + mac_dense_rep + mac_f32 + mac_attn_1024 + mac_experts_c0
    tot_mac_ideal_div3 = (
        (30 * (2 * 16384 * 3072 + 16384 * 1024 + 64 * 512 * 192 + 16384 * 512)
         + 12 * (2 * 8192 * 3072 + 8192 * 1024 + 32 * 512 * 192 + 8192 * 512)
         + 41 * (3 * 1536 * 3072) + 3 * 13824 * 3072
         + mac_dense_rep + mac_f32
         + 30 * 64 * 512 * 1088 + 12 * 32 * 1024 * 1088
         + 41 * 16 * 3 * 1536 * 1536) / 3.0
    )

    print(f"Per-token MACs on card 0 (G MAC): dense_split={mac_dense_split_c0/1e9:.3f}, dense_rep={mac_dense_rep/1e9:.3f}, "
          f"experts={mac_experts_c0/1e9:.3f}, attn@1k={mac_attn_1024/1e9:.3f}, f32={mac_f32/1e9:.3f}, total={tot_mac_c0/1e9:.3f}")
    print(f"Hard FP32 FMA ceiling (100% peak 6.624 TMAC/s/card): ideal_no_rep={PEAK_MAC_S/tot_mac_ideal_div3:.1f} tok/s, "
          f"kWhole_card0={PEAK_MAC_S/tot_mac_c0:.1f} tok/s")
    print()

    # Exchange payload per layer: 2 exchanges * B * 1024 cells * 16 B = 2 * B * 16384 B, pushed to 2 peers (x8 card sends 2x = 64 KB/tok/layer)
    # 84 exchanges/step: 84 * (SYNC_US + 2 * B * 16384 / X8_BW * 1e6)
    ex_us_per_tok_plain = lambda B: (84 * SYNC_US + 84 * (2 * B * 16384 / X8_BW * 1e6)) / B
    # Launch overhead: ~1750 launches for 42 layers in plain ModelBuilder (~5.2 ms / B)
    launch_us_per_tok = lambda B: 1750 * LAUNCH_US / B

    print(f"{'B':>5} | {'src':>14} | {'exp_v3':>6} {'exp_v5':>6} | {'dense':>6} {'attn':>5} {'exch':>5} {'lnch':>5} | "
          f"{'v3_tok/s':>8} {'v5_tok/s':>8} {'optFP32':>8} | {'distinct':>8}")
    print("-" * 112)
    for B in (32, 64, 128, 256, 512, 1024, 2048):
        rt, _ = route_tasks_for_batch(by_layer, B)
        exp_v3 = 0.0
        exp_v5 = 0.0
        distinct_avg = 0.0
        src = ""
        for l in range(1, 42):
            tasks, d, src = rt[l]
            distinct_avg += d / 41.0
            gf, uf, df = gate_fmt(l), up_fmt(l), down_fmt(l)
            for T, cnt in tasks.items():
                if gf == uf:
                    exp_v3 += cnt * V3_GU_US_PER_TASK[gf][T]
                    exp_v5 += cnt * v5_gu_us(gf, T)
                else:
                    # Layer 15 split: ~0.55 of fused gate+up each
                    exp_v3 += cnt * 0.55 * (V3_GU_US_PER_TASK[gf][T] + V3_GU_US_PER_TASK[uf][T])
                    exp_v5 += cnt * 0.55 * (v5_gu_us(gf, T) + v5_gu_us(uf, T))
                exp_v3 += cnt * V3_DN_US_PER_TASK[df][T]
                exp_v5 += cnt * v5_dn_us(df, T)
        exp_v3 /= B
        exp_v5 /= B

        # Q8 dense efficiency interpolates from MEASURED 0.48 at B=32 to MEASURED 0.579 at B>=256
        q8_eff = Q8_MEASURED_EFF_32 if B == 32 else (0.53 if B == 64 else (0.56 if B == 128 else Q8_MEASURED_EFF_LARGE))
        dense_us = ((mac_dense_split_c0 + mac_dense_rep) / (PEAK_MAC_S * q8_eff) + mac_f32 / (PEAK_MAC_S * 0.45)) * 1e6
        # Attention core + query/turn/gate/site ESTIMATE: 0.45 of FP32 peak at B=32..0.60 at B>=256
        attn_eff = 0.45 if B == 32 else (0.52 if B == 64 else 0.60)
        attn_us = (mac_attn_1024 / (PEAK_MAC_S * attn_eff)) * 1e6
        ex_us = ex_us_per_tok_plain(B)
        ln_us = launch_us_per_tok(B)

        tot_v3 = exp_v3 + dense_us + attn_us + ex_us + ln_us
        tot_v5 = exp_v5 + dense_us + attn_us + ex_us + ln_us

        # Optimized FP32 ceiling (ESTIMATE): kBalanced splits q_a/kv_a/ix_k/router/routed_down (~55% of rep),
        # Q8 hits 0.72 of FP32 peak (with 2-row/better ILP), exchange fully overlapped (0 exposed),
        # L41 last-token skip (-1.9%), experts hit 0.65 of FP32 peak at large T
        dense_opt = ((mac_dense_split_c0 + 0.45 * mac_dense_rep) / (PEAK_MAC_S * 0.72) + mac_f32 / (PEAK_MAC_S * 0.60)) * 1e6
        attn_opt = (mac_attn_1024 / (PEAK_MAC_S * 0.70)) * 1e6
        exp_opt = max(exp_v5 * 0.75, mac_experts_c0 / (PEAK_MAC_S * 0.70) * 1e6)
        tot_opt = (dense_opt + attn_opt + exp_opt + ln_us * 0.5) * 0.981

        print(f"{B:5d} | {src:>14} | {exp_v3:6.0f} {exp_v5:6.0f} | {dense_us:6.0f} {attn_us:5.0f} {ex_us:5.0f} {ln_us:5.0f} | "
              f"{1e6/tot_v3:8.1f} {1e6/tot_v5:8.1f} {1e6/tot_opt:8.1f} | {distinct_avg:8.1f}")

if __name__ == "__main__":
    main()
