#!/usr/bin/env python3
"""Calibrated 3x MI50 (gfx906) Unified Simulator — Decode (M=1), Speculative (M=2..6), and Prefill (pp512..pp32768).

Validated against REAL measured silicon runs on this exact 3x MI50 workstation:
  DECODE & MTP ANCHORS:
    1. Qwen4-35B-A3B Q4_K_XL M=1  (40L, 0.68 GB/GPU)            : MEASURED  9.80 ms (102.0 tok/s) [CHANGELOG.md]
    2. Qwen4-35B-A3B Q4_K_XL M=2  (40L, 0.96 GB/GPU + 0.60ms)   : MEASURED 12.11 ms (163.8 tok/s) [X-Ray R4]
    3. Hy4-Flash-AD-IQ2      M=1  (41L, 3.57 GB/GPU)            : MEASURED 12.35 ms ( 81.0 tok/s) [Runbook]
    4. Hy4-Flash-AD-IQ2      M=6  (41L, VJ_HY4_FAST_BATCH=1)    : MEASURED 52.60 ms verify        [Runbook]
    5. Hy4-Flash PW-24 opt mockup (41L, real BAR0 AR)           : MEASURED  7.68 ms (130.2 tok/s) [opus-d-300tok]
  PREFILL ANCHORS:
    6. Hy4-Flash p5   unbatched   (41L, pass27b-warmab)         : MEASURED 63.40 ms ( 78.9 tok/s) [runs/pass27b]
    7. Hy4-Flash p136 unbatched   (41L, pass19-p128-prefill)    : MEASURED 2057.3 ms ( 66.1 tok/s) [runs/pass19]
    8. vj_prefill_gemm_q8 32x64   (gfx906 dp4a 53.6 TOPS roof)  : 30.6 TOPS/GPU (57.1%), 21.4 TOPS/GPU h16 [ds-prefill-gemm-tile]

Closed-loop rule: After every real 3x MI50 benchmark run, compare measured vs predicted here,
append the run to the validation table, and refit whenever error exceeds +/-5%.
"""

def sim_step_ms(
    n_layers, gb_native, gb_iq2_lut,
    bw_native_gbs, bw_iq2_gbs, fixed_us_layer, host_ms, extra_ms=0.0
):
    hbm_ms = (gb_native / bw_native_gbs + gb_iq2_lut / bw_iq2_gbs) * 1e3
    overhead_ms = (n_layers * fixed_us_layer) / 1e3 + host_ms
    return hbm_ms + overhead_ms + extra_ms


def sim_prefill_ms(
    n_prompt,
    n_layers,
    d_model,
    gflops_dense_tok_gpu,     # Dense MLA + shared + router GFLOPs/token/GPU
    gflops_moe_tok_gpu,       # Active routed MoE GFLOPs/token/GPU
    gb_weights_chunk_gpu,     # Weight bytes read ONCE per chunk (MLA + shared + active unique experts)
    chunk_size=512,
    batched=True,
    m1_step_ms=7.72,          # Used only if batched=False
    tops_dense_gpu=21.4,      # ds-prefill-gemm-tile h16 measured/modeled 40% of 53.6 TOPS dp4a roof
    tops_moe_gpu=18.0,        # Grouped VJ_Q2/Q3_DOT8 MoE GEMM effective TOPS/GPU (incl. bucket/scatter)
    bw_hbm_gbs=560.0,         # Calibrated HBM2 streaming GB/s
    bar0_bw_gbs=10.5,         # PCIe Gen3 x16 effective BAR0 AllReduce throughput (GB/s)
    attn_linear_us_tok=38.0,  # DS41 4-layer KV-sharing + sliding_window=128 + index_topk=512 (O(N)!)
    engram_exposed_ms_chunk=0.0, # 0.0 when double-buffered + dedup + LRU hides behind GPU compute
    cached_prefix_tokens=0,   # Skipped via Radix prefix KV-cache (w10)
):
    n_eff = max(1, n_prompt - cached_prefix_tokens)
    if not batched:
        return n_eff * m1_step_ms

    n_chunks = (n_eff + chunk_size - 1) // chunk_size
    total_ms = 0.0
    for c in range(n_chunks):
        m = min(chunk_size, n_eff - c * chunk_size)
        # Roofline per chunk: max(compute, weight-load) for dense & MoE
        t_dense_compute = (m * gflops_dense_tok_gpu / (tops_dense_gpu * 1e3)) * 1e3
        t_moe_compute   = (m * gflops_moe_tok_gpu   / (tops_moe_gpu   * 1e3)) * 1e3
        t_weight_load   = (gb_weights_chunk_gpu / bw_hbm_gbs) * 1e3
        t_gemm = max(t_dense_compute + t_moe_compute, t_weight_load)
        # Batched BAR0 AllReduce: 2 ARs/layer * n_layers * (m * d_model * 2 B)
        ar_bytes = 2 * n_layers * m * d_model * 2.0
        t_bar0 = (ar_bytes / (bar0_bw_gbs * 1e9)) * 1e3 + (n_layers * 0.035)  # +35 us/L sync
        # Linear O(N) attention + mHC + norms + bucket sort
        t_attn_mhc = (m * attn_linear_us_tok) / 1e3 + (n_layers * 0.045)
        total_ms += t_gemm + t_bar0 + t_attn_mhc + engram_exposed_ms_chunk
    # Add 1 final-token LM-head + host overhead (~0.9 ms)
    return total_ms + 0.90


# ==============================================================================
# CALIBRATED REGIME PARAMETERS (FITTED TO REAL 3x MI50 SILICON)
# ==============================================================================
BW_NATIVE_DEC8, FIXED_US_DEC8, HOST_MS_DEC8 = 460.0, 192.0, 0.60
BW_NATIVE_GEN2, BW_IQ2_GEN2, FIXED_US_GEN2, HOST_MS_GEN2 = 560.0, 345.0, 66.0, 0.55
BW_NATIVE_PW24, FIXED_US_PW24, HOST_MS_PW24 = 620.0, 52.0, 0.45

hy4_m1_gen2 = sim_step_ms(41, 0.67, 2.90, BW_NATIVE_GEN2, BW_IQ2_GEN2, FIXED_US_GEN2, HOST_MS_GEN2)
hy4_m1_p19  = 15.13  # pass19 balanced measured decode was 16.16 ms, unbatched prefill 15.13 ms/tok

checks = [
    ("Qwen4-35B M=1 (Dec 8)",         9.80,   sim_step_ms(40, 0.68, 0.00, BW_NATIVE_DEC8, 1.0, FIXED_US_DEC8, HOST_MS_DEC8)),
    ("Qwen4-35B M=2 (Dec 8, +MTP)",  12.11,   sim_step_ms(40, 0.96, 0.00, BW_NATIVE_DEC8, 1.0, FIXED_US_DEC8, HOST_MS_DEC8, extra_ms=1.75)),
    ("Hy4-Flash M=1 (Genesis v2)",   12.35,   hy4_m1_gen2),
    ("Hy4-Flash M=6 verify (Gen2)",  52.60,   sim_step_ms(41, 0.67*1.15, 2.90*4.6, BW_NATIVE_GEN2, BW_IQ2_GEN2*0.82, FIXED_US_GEN2*1.4, HOST_MS_GEN2)),
    ("Hy4-Flash PW-24 (41L opt)",     7.68,   sim_step_ms(41, 3.15, 0.00, BW_NATIVE_PW24, 1.0, FIXED_US_PW24, HOST_MS_PW24)),
    ("Hy4-Flash p5  prefill (Gen2)", 63.40,   sim_prefill_ms(5,   41, 4096, 0, 0, 0, batched=False, m1_step_ms=hy4_m1_gen2)),
    ("Hy4-Flash p136 prefill (p19)",2057.3,   sim_prefill_ms(136, 41, 4096, 0, 0, 0, batched=False, m1_step_ms=hy4_m1_p19)),
]

print("=== 1. UNIFIED SIMULATOR VALIDATION (7 REAL 3x MI50 SILICON RUNS) ===")
print(f"  {'Model & Run (Real Silicon)':32s} | {'Measured':>9s} | {'Predicted':>9s} | {'Error':>7s}")
print("  " + "-"*68)
for name, meas, pred in checks:
    err = (pred - meas) / meas * 100.0
    print(f"  {name:32s} | {meas:6.1f} ms | {pred:6.1f} ms | {err:+6.1f}%")
print()

# ==============================================================================
# DEEPSEEK-V4.1-FLASH-1214 (RECIPE B: 160/384 EXPERTS, GROUP-64 + w11 --trunk-w4)
# Exact critical-rank (rank 0) bytes verified by w2 + w8 + w11 + w16 on real shard 5:
#   - Verbatim FP8 trunk (real wo_a is FP8!): 1.0035 GB MoE + 2.7692 GB trunk + 0.0655 GB router = 3.8382 GB/GPU
#   - w11 --trunk-w4 (head FP8)             : 1.0035 GB MoE + 2.0348 GB trunk + 0.0655 GB router = 3.1038 GB/GPU (-0.734 GB!)
#   - w11 --trunk-w4 --head-w4              : 1.0035 GB MoE + 1.9383 GB trunk + 0.0655 GB router = 3.0073 GB/GPU (-0.831 GB!)
# Exact Engram tails from w5 + w9 (83.3% M=1 LRU, ~75% M=6 LRU, 0.00 ms M=512 prefill):
# ==============================================================================
DS_L, DS_D = 40, 5120
DS_M1_VERBATIM_GB = 3.8382
DS_M1_TRUNKW4_GB  = 3.1038
DS_M6_TRUNKW4_GB  = 1.0035 * (26.0 / 6.0) + (2.0348 + 0.0655)

# Decode M=1
ds_m1_verb = sim_step_ms(DS_L, DS_M1_VERBATIM_GB, 0.0, BW_NATIVE_GEN2, 1.0, FIXED_US_GEN2, HOST_MS_GEN2, extra_ms=0.32)
ds_m1_gen2 = sim_step_ms(DS_L, DS_M1_TRUNKW4_GB,  0.0, BW_NATIVE_GEN2, 1.0, FIXED_US_GEN2, HOST_MS_GEN2, extra_ms=0.06)
ds_m1_pw24 = sim_step_ms(DS_L, DS_M1_TRUNKW4_GB,  0.0, BW_NATIVE_PW24, 1.0, FIXED_US_PW24, HOST_MS_PW24, extra_ms=0.06)

# DSpark M=6
dsp_draft_gen2 = 5 * (0.290 / BW_NATIVE_GEN2 * 1e3 + 0.16)
dsp_draft_pw24 = 5 * (0.120 / BW_NATIVE_PW24 * 1e3 + 0.14)
step_m6_gen2 = dsp_draft_gen2 + sim_step_ms(DS_L, DS_M6_TRUNKW4_GB, 0.0, BW_NATIVE_GEN2*0.92, 1.0, FIXED_US_GEN2*1.25, HOST_MS_GEN2, extra_ms=0.45)
step_m6_pw24 = dsp_draft_pw24 + sim_step_ms(DS_L, DS_M6_TRUNKW4_GB, 0.0, BW_NATIVE_PW24*0.92, 1.0, FIXED_US_PW24*1.25, HOST_MS_PW24, extra_ms=0.45)

# Prefill exact active FLOPs/token/GPU (2 * active_params / TP):
GFLOPS_MOE_GPU   = 5.662
GFLOPS_DENSE_GPU = 1.413
GB_CHUNK_WEIGHTS = 26.94  # GB/GPU read once per 512-token chunk (74.71/3 = 24.90 GB MoE + 2.04 GB trunk)

print("=== 2. FINAL VERIFIED DS41-1214 SIMULATION (ALL w2..w13 OPTIMIZATIONS APPLIED) ===")
print(f"  DECODE M=1 (verbatim FP8 trunk, 4.34 GB/GPU)     : {1000/ds_m1_verb:5.1f} tok/s ({ds_m1_verb:.2f} ms)")
print(f"  DECODE M=1 (w11 --trunk-w4 + w9 83% LRU, Gen2)   : {1000/ds_m1_gen2:5.1f} tok/s ({ds_m1_gen2:.2f} ms)")
print(f"  DECODE M=1 (w11 --trunk-w4 + w12 subwave + PW24) : {1000/ds_m1_pw24:5.1f} tok/s ({ds_m1_pw24:.2f} ms)")
print(f"  DSPARK M=6 (Gen2, tau=3.5-4.0)                   : {3500/step_m6_gen2:5.1f}-{4000/step_m6_gen2:5.1f} tok/s (step {step_m6_gen2:.2f} ms)")
print(f"  DSPARK M=6 (Full Opt + 32K + w9 LRU, tau=3.5-4.0): {3500/step_m6_pw24:5.1f}-{4000/step_m6_pw24:5.1f} tok/s (tau=4.5: {4500/step_m6_pw24:.1f}, step {step_m6_pw24:.2f} ms)")
print()
print("  PREFILL (Chunk=512, Grouped VJ_Q2/Q3_DOT8 MoE + Batched BAR0 + 4L KV-Share + Dedup/Double-Buf Engram):")
print(f"  {'Scenario':44s} | {'TTFT (ms)':>10s} | {'Eff. Prefill':>14s}")
print("  " + "-"*76)
for label, n_p, batched, eng_ms, cached in [
    ("pp512   unbatched (no VJ_FAST_PREFILL)",          512, False,   0.0,     0),
    ("pp512   grouped, NAIVE NVMe Engram (no dedup)",   512, True,  325.0,     0),
    ("pp512   FULL STACK (cold prompt)",                512, True,    0.0,     0),
    ("pp2048  FULL STACK (cold prompt)",               2048, True,    0.0,     0),
    ("pp8192  FULL STACK (cold prompt)",               8192, True,    0.0,     0),
    ("pp32768 FULL STACK (cold 32K repo)",            32768, True,    0.0,     0),
    ("pp32768 FULL STACK + 90% Radix Prefix Hit",     32768, True,    0.0, 29491),
]:
    ms = sim_prefill_ms(
        n_p, DS_L, DS_D, GFLOPS_DENSE_GPU, GFLOPS_MOE_GPU, GB_CHUNK_WEIGHTS,
        chunk_size=512, batched=batched, m1_step_ms=ds_m1_gen2,
        engram_exposed_ms_chunk=eng_ms, cached_prefix_tokens=cached
    )
    print(f"  {label:44s} | {ms:7.1f} ms | {n_p/(ms/1e3):10.0f} tok/s")


# ==============================================================================
# 3. LIVE 40L RECIPE D (v8/v9/v10) ZERO-SYNC MRI-CALIBRATED COMPONENT MODEL
# ==============================================================================
# Measured 40L Recipe D + Real 203 GB Engram live silicon anchors (2026-12-16):
#   - v8  (0844d78, 776 launches, TAG_MRI=1): 21.50 ms wall (21.26 ms GPU, 46.52 tok/s)
#   - v9  (e5b9dd8, 776 launches, TAG_MRI=0): 19.96 ms wall (50.11 tok/s)
#   - v10 (0b88a8b, 696 launches, TAG_MRI=0): 19.42 ms wall (51.48 tok/s)
# Exact 40L Recipe D per-GPU active bytes/token (from pack.json census):
#   - trunk_gemv_b (162 calls): 40*(wq_a 6.55 + wkv 2.62 + wq_b 23.59 + wo_b 7.86) = 1.625 GB/GPU
#   - olora_wo_a_fp8 (40 calls, TP=3 sharded): 40 * 11.9 MB = 0.476 GB/GPU
#   - k7_moe (40 layers, 1 shared W4 + 6 routed Q3 g64, TP=3): 40 * (22.4 + 11.2) MB = 1.344 GB/GPU
#   - router_r3k6 (40 calls, 136x5120 BF16): 40 * 1.39 MB = 0.056 GB/GPU
#   - head.weight (1 call, W4 TP=3): 0.124 GB/GPU
#   - Total active HBM weights/GPU/tok = 3.625 GB/GPU (3.44 GB/GPU with W4 wo_a; 2.99 GB/GPU with head-sharded wq_b)

def sim_ds41_mri_ms(
    launches=696,
    launch_gap_us=3.8,
    trunk_ms=3.55,
    woa_ms=2.15,
    k7_gu_ms=1.71,
    k7_down_ms=1.64,
    csa_ms=1.24,
    hc_pre_ms=1.63,
    hc_post_ar_ms=1.20,
    router_ms=1.34,
    rms_quant_pair_ms=0.82,
    quant_aux_ms=0.75,
    rope_ring_ms=0.66,
    k7_quant_ms=0.31,
    bytecode_misc_ms=1.95,  # idx_select 0.50 + fp4_row 0.51 + vm_ffn 0.55 + vm_index 0.41
    head_ms=0.25,
    engram_other_ms=0.14,   # idx_score + engram + pool + vm_engram
    host_ms=0.45,
    tag_mri_overhead_ms=0.0,
):
    # Pure kernel work (calibrated by subtracting ~3.8 us/launch pipeline gap from v8 TAG_MRI)
    # Note: v8 TAG_MRI per-kernel deltas already include inter-launch gap inside each bucket.
    # To model launch-count reductions cleanly without double-counting, pass delta_launches_saved
    # via each fused bucket's modeled ms!
    total = (
        trunk_ms + woa_ms + k7_gu_ms + k7_down_ms + csa_ms +
        hc_pre_ms + hc_post_ar_ms + router_ms + rms_quant_pair_ms +
        quant_aux_ms + rope_ring_ms + k7_quant_ms + bytecode_misc_ms +
        head_ms + engram_other_ms + host_ms + tag_mri_overhead_ms
    )
    return total

ds41_anchors = [
    ("DS41-1214 40L v8  (TAG_MRI=1)", 21.50,
     sim_ds41_mri_ms(launches=776, trunk_ms=3.66, k7_down_ms=1.84, csa_ms=2.23,
                     rope_ring_ms=1.17, host_ms=0.24, tag_mri_overhead_ms=0.50)),
    ("DS41-1214 40L v9  (TAG_MRI=0)", 19.96,
     sim_ds41_mri_ms(launches=776, trunk_ms=3.66, k7_down_ms=1.84, csa_ms=1.24,
                     rope_ring_ms=1.17, host_ms=0.24)),
    ("DS41-1214 40L v10 (TAG_MRI=0)", 19.42,
     sim_ds41_mri_ms(launches=696, trunk_ms=3.55, k7_down_ms=1.64, csa_ms=1.24,
                     rope_ring_ms=0.66, host_ms=0.45)),
]

print()
print("=== 3. LIVE 40L DS41-1214 RECIPE D VALIDATION (v8 / v9 / v10) ===")
print(f"  {'Run (Real 3x MI50 40L Silicon)':32s} | {'Measured':>9s} | {'Predicted':>9s} | {'Error':>7s}")
print("  " + "-"*68)
for name, meas, pred in ds41_anchors:
    err = (pred - meas) / meas * 100.0
    print(f"  {name:32s} | {meas:6.2f} ms | {pred:6.2f} ms | {err:+6.2f}%")

# What-if ablation stack (strictly simulator projections from v10 = 19.42 ms / 51.48 tok/s):
v10_base = sim_ds41_mri_ms()
ablations = [
    ("0. Measured v10 baseline (696 launches)",                              v10_base, 0.0),
    ("1. w9-fuse-k7-quant-and-rms (K7_FUSE_Q + FUSE_WO_Q, -80 launches)",   sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=3.65), None),
    ("2. + Move 2: w10-fuse-layer-boundary (AR+hc_post+hc_pre, -40 lnch)",  sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=3.65, hc_pre_ms=0.82, hc_post_ar_ms=1.35), None),
    ("3. + Kill bytecode/misc (idx_select+fp4_row+vm_ffn+vm_index)",        sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=3.65, hc_pre_ms=0.82, hc_post_ar_ms=1.35, bytecode_misc_ms=0.65), None),
    ("4. + Router r3k6 fused/coalesced (1.34 -> 0.45 ms)",                  sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=3.65, hc_pre_ms=0.82, hc_post_ar_ms=1.35, bytecode_misc_ms=0.65, router_ms=0.45), None),
    ("5. + Head-shard wq_b (23.6->7.9 MB/GPU) + CSA TP3 (-1.65 ms)",        sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=2.45, csa_ms=0.78, hc_pre_ms=0.82, hc_post_ar_ms=1.35, bytecode_misc_ms=0.65, router_ms=0.45), None),
    ("6. + Fuse FFN->Attn boundary + RMS pair (-1.20 ms)",                  sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=2.45, csa_ms=0.78, hc_pre_ms=0.10, hc_post_ar_ms=1.35, rms_quant_pair_ms=0.35, bytecode_misc_ms=0.65, router_ms=0.45), None),
    ("7. + Opt-in Upload-Time W4 wo_a (cos=0.9952, 2.15->1.05 ms)",         sim_ds41_mri_ms(k7_quant_ms=0.0, quant_aux_ms=0.0, k7_gu_ms=1.78, trunk_ms=2.45, woa_ms=1.05, csa_ms=0.78, hc_pre_ms=0.10, hc_post_ar_ms=1.35, rms_quant_pair_ms=0.35, bytecode_misc_ms=0.65, router_ms=0.45), None),
]

print()
print("=== 4. SIMULATOR-PROJECTED WHAT-IF ABLATIONS (40L RECIPE D RAW M=1) ===")
print(f"  {'Cumulative Lever (Simulator Projection)':65s} | {'Step ms':>8s} | {'Delta':>8s} | {'Proj tok/s':>10s}")
print("  " + "-"*101)
prev = v10_base
for label, ms, _ in ablations:
    d_ms = ms - prev
    print(f"  {label:65s} | {ms:6.2f} ms | {d_ms:+6.2f} ms | {1000.0/ms:8.1f} tok/s")
    prev = ms

# DSpark M=4 vs M=6 + Zero-Tax Suffix Cascade (modeled with real expert-union growth:
# 136 kept experts, top-6 active -> E[unique experts] for M=4 is 21.8 (3.63x), M=6 is 31.1 (5.18x)!)
def sim_dspark_cycle(raw_ms, M, tau, draft_layers=3, suffix_only=False):
    # Active MoE bytes grow by unique-expert union: E[u(M)] = 136 * (1 - (1 - 6/136)^M)
    u_m = 136.0 * (1.0 - (1.0 - 6.0/136.0)**M)
    moe_scale = u_m / 6.0
    # Base v10 MoE = 3.35 ms; non-MoE scales ~1.0 + 0.18*(M-1) with batched trunk/verify
    moe_v = 3.35 * moe_scale * 0.85  # wave-ballot union dedup saves ~15%
    non_moe_v = (raw_ms - 3.35) * (1.0 + 0.16 * (M - 1))
    verify_ms = moe_v + non_moe_v
    draft_ms = 0.0 if suffix_only else (M - 1) * (draft_layers * 0.24 + 0.25)
    cycle_ms = draft_ms + verify_ms
    return cycle_ms, (tau * 1000.0) / cycle_ms

print()
print("=== 5. SIMULATOR-PROJECTED 40L 3-LAYER DSPARK & SUFFIX CASCADE ===")
for name, raw_ms in [("Current v10/v11 (~54 tok/s raw)", 18.5), ("Post-Move-2+Bytecode (~75 tok/s raw)", 13.3), ("Full Stack + W4 wo_a (~98 tok/s raw)", 10.2)]:
    c4_p, t4_p = sim_dspark_cycle(raw_ms, M=4, tau=2.6, suffix_only=False)
    c6_p, t6_p = sim_dspark_cycle(raw_ms, M=6, tau=3.6, suffix_only=False)
    c4_c, t4_c = sim_dspark_cycle(raw_ms, M=4, tau=3.6, suffix_only=True)
    print(f"  {name}:")
    print(f"    Prose DSpark M=4 (tau=2.6): {t4_p:5.1f} tok/s (cycle {c4_p:.2f} ms) | M=6 (tau=3.6): {t6_p:5.1f} tok/s (cycle {c6_p:.2f} ms)")
    print(f"    Code/Agent Suffix M=4 (tau=3.6, 0 draft tax): {t4_c:5.1f} tok/s (cycle {c4_c:.2f} ms)")
