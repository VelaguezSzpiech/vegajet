#!/usr/bin/env python3
"""First-principles prefill physics & bottleneck model for Mistral 5 Nano (nemochonk_nano_tp3) on 3x MI50."""
import json, math

SPEC = "/srv/dev-bulk/builds/m5n/neonprefill/work/math_engine/specs/models/nemochonk_nano_tp3.json"
HW = "/srv/dev-bulk/builds/m5n/neonprefill/work/math_engine/specs/hw/3x_mi50_gfx906.json"
m = json.load(open(SPEC))
hw = json.load(open(HW))

# Constants from verified specs & real rig measurements
BW_HBM_PEAK = hw["min_gpu_hbm_bw_gbs"] * 1e9  # 839.709 GB/s
BW_HBM_EFF = 0.80 * BW_HBM_PEAK               # ~672 GB/s realistic streaming
DP4A_TOPS = hw["compute_peaks_per_gpu"]["dp4a_int8_tops"] * 1e12  # 53.6 TOPS (26.8 TMAC/s)
FP32_TFLOPS = hw["compute_peaks_per_gpu"]["fp32_tflops"] * 1e12   # 13.4 TFLOPS (6.7 TFMA/s)
# Real measured PCIe BAR0 bandwidth to x8 card <pci-45> = 6.85 GB/s!
BAR0_BW_REAL = 6.85e9
BAR0_LAT_US = 10.8  # measured in wins/work/prof_tp3.log (for small payload)

# Exact architecture
D = 3072
N_GDP = 32
N_SATTN = 8
N_MOE = 28
N_DENSE = 4
N_BLK = 40
HS = 1376   # critical rank 0/1
DENSE_H = 4096  # per rank
LAT = 768
E_TOTAL = 512
TOPK = 10
B_Q8 = 1.0625   # 34/32 bytes per param
B_MXFP4 = 0.53125  # 17/32 bytes per param

# Exact per-rank (rank 0 critical) bytes for each matrix group per chunk M:
# 1. GDP blocks (32):
#   q [1024, 3072], k [3072, 3072], v [1536, 3072], og [512, 3072] -> total 6144 x 3072 Q8
#   ssm_alpha [8, 3072], ssm_beta [24, 3072] -> total 32 x 3072 Q8
#   o [3072, 512] Q8
gdp_q8_params = N_GDP * ((6144 + 32) * D + D * 512)
gdp_q8_bytes = gdp_q8_params * B_Q8

# 2. Sparse Attn blocks (8), rank 0 has 6 heads (critical):
#   q [1536, 3072], k [256, 3072], v [256, 3072], idx_k [128, 3072], idx_q [512, 3072] -> 2688 x 3072 Q8
#   o [3072, 1536] Q8
#   idx_proj [4, 3072] F32
sattn_q8_params = N_SATTN * (2688 * D + D * 1536)
sattn_q8_bytes = sattn_q8_params * B_Q8

# 3. Dense FFN blocks (4):
#   up [4096, 3072], down [3072, 4096] Q8
dense_q8_params = N_DENSE * (2 * DENSE_H * D)
dense_q8_bytes = dense_q8_params * B_Q8

# 4. MoE dense parts (28):
#   shared up [1376, 3072], shared down [3072, 1376] Q8
#   lat_down [768, 3072] Q8 (replicated)
#   lat_up [3072, 768] Q8 (replicated currently -> or col-sharded 256/rank!)
#   router gate [512, 3072] BF16 (2 B/param, replicated)
moe_sh_params = N_MOE * (2 * HS * D)
moe_lat_down_params = N_MOE * (LAT * D)
moe_lat_up_params_rep = N_MOE * (D * LAT)
moe_lat_up_params_sharded = N_MOE * (D * (LAT // 3))
router_params = N_MOE * (E_TOTAL * D)

trunk_q8_bytes_rep = (gdp_q8_params + sattn_q8_params + dense_q8_params + moe_sh_params + moe_lat_down_params + moe_lat_up_params_rep) * B_Q8
trunk_q8_bytes_sh = (gdp_q8_params + sattn_q8_params + dense_q8_params + moe_sh_params + moe_lat_down_params + moe_lat_up_params_sharded) * B_Q8
router_bf16_bytes = router_params * 2.0

# 5. Routed MoE experts (28 layers x E_uniq experts):
#   Per expert per card: w1 [1376, 768] + w2 [768, 1376] = 2 * 1376 * 768 params MXFP4
exp_params_each = 2 * HS * LAT
exp_bytes_each = exp_params_each * B_MXFP4

# 6. LM head (once per PROMPT, not per chunk!):
#   output.weight [87392, 3072] Q8 = 285.2 MB -> 0.4 ms ONCE per prompt!
lm_head_bytes = 87392 * D * B_Q8

# 7. MTP block append (if MTP is on):
#   eh_proj [3072, 6144] Q8 + attn_k [256, 3072] + attn_v [256, 3072] + idx_k [128, 3072] Q8
mtp_append_params = D * 2 * D + (256 + 256 + 128) * D
mtp_append_bytes = mtp_append_params * B_Q8

print(f"=== Trunk weight bytes/card (per chunk, no LM head) ===")
print(f"  GDP (32L):      {gdp_q8_bytes/1e6:7.1f} MB ({gdp_q8_params/1e6:7.1f} M params)")
print(f"  SAttn (8L):     {sattn_q8_bytes/1e6:7.1f} MB ({sattn_q8_params/1e6:7.1f} M params)")
print(f"  DenseFFN (4L):  {dense_q8_bytes/1e6:7.1f} MB ({dense_q8_params/1e6:7.1f} M params)")
print(f"  MoE shared:     {moe_sh_params*B_Q8/1e6:7.1f} MB")
print(f"  MoE lat_down:   {moe_lat_down_params*B_Q8/1e6:7.1f} MB")
print(f"  MoE lat_up rep: {moe_lat_up_params_rep*B_Q8/1e6:7.1f} MB (sharded: {moe_lat_up_params_sharded*B_Q8/1e6:.1f} MB)")
print(f"  Router BF16:    {router_bf16_bytes/1e6:7.1f} MB (F32 would be {router_bf16_bytes*2/1e6:.1f} MB)")
print(f"  TOTAL TRUNK:    {(trunk_q8_bytes_rep + router_bf16_bytes)/1e6:7.1f} MB (with lat_up sharded: {(trunk_q8_bytes_sh + router_bf16_bytes)/1e6:.1f} MB)")
print(f"  LM head (1x):   {lm_head_bytes/1e6:7.1f} MB ({lm_head_bytes/BW_HBM_EFF*1e3:.2f} ms once)")
print(f"  MTP append:     {mtp_append_bytes/1e6:7.1f} MB")
print()

def e_uniq(M, alpha=1.0):
    # alpha=1.0 uniform; real text often has ~0.65-0.85 of uniform unique experts
    return E_TOTAL * (1.0 - (1.0 - TOPK / E_TOTAL) ** (M * alpha))

print("=== Per-chunk breakdown (40 blocks, prompt L=2048, FP16 BAR0 AR, GDP chunked) ===")
print(f"{'M':>4} {'Euniq':>6} {'TrunkGB':>7} {'ExpGB':>6} {'TotGB':>6} | {'HBM_ms':>6} {'DP4A_ms':>7} {'GDP_r':>6} {'AR_fp32':>7} {'AR_fp16':>7} {'Attn':>5} | {'Sum_ms':>7} {'tok/s':>7}")
for M in [16, 24, 32, 48, 60, 64, 128, 256]:
    eu = e_uniq(M)
    exp_gb = N_MOE * eu * exp_bytes_each / 1e9
    trunk_gb = (trunk_q8_bytes_sh + router_bf16_bytes) / 1e9
    tot_gb = trunk_gb + exp_gb

    # HBM floor at 75% peak (630 GB/s) for weights
    hbm_ms = tot_gb * 1e9 / (0.75 * BW_HBM_PEAK) * 1e3

    # Compute: DP4A MACs per chunk:
    # Trunk Q8 MACs: M * trunk_params_sh
    trunk_macs = M * (gdp_q8_params + sattn_q8_params + dense_q8_params + moe_sh_params + moe_lat_down_params + moe_lat_up_params_sharded)
    # Routed MoE MACs: M * TOPK * N_MOE * exp_params_each
    moe_macs = M * TOPK * N_MOE * exp_params_each
    # Router BF16 MACs (FP32 FMA): M * router_params
    router_macs = M * router_params
    # Assume 25% of peak DP4A (6.7 TMAC/s) for Q8 GEMM + MoE GEMM, and 30% FP32 FMA for router
    dp4a_ms = (trunk_macs + moe_macs) / (0.25 * DP4A_TOPS / 2) * 1e3 + router_macs / (0.30 * FP32_TFLOPS / 2) * 1e3

    # GDP recurrence (32 layers):
    # Serial recur across M tokens: per token 3 Householder updates on S[64][128] = 3 * 2 * 8192 = 49,152 FMAs/head.
    # Plus q dot S = 8192 FMAs/head. Total 57,344 FMAs/head/token.
    # With 8 heads on 60 CUs: if 1 WG/head -> 8 WGs (13% of GPU!).
    # Wait: if 4 WGs/head (rows split 16x4) -> 32 WGs (53% of GPU) or 8 WGs/head -> 64 WGs (100% of GPU)!
    # Measured in INTERFACES.md for 1-WG/head vj_m5n_gdp_recur: 5.4 us/token/layer!
    # At 5.4 us/tok/layer * 32 layers = 172.8 us/tok -> for M=32 that's 5.53 ms!
    # Wait: with 4-WG/head or 8-WG/head chunked recurrence (OR WY chunk-parallel!), rows are independent!
    # With 8 WGs/head (64 WGs/layer, 8 rows/WG, 8 state floats/thread): ~4x-6x faster -> ~1.0-1.5 us/tok/layer -> 32-48 us/tok!
    gdp_recur_serial_ms = M * 0.0054 * N_GDP  # current 1-WG/head measured 5.4 us/tok/layer
    gdp_recur_opt_ms = M * 0.0012 * N_GDP     # 8-WG/head / WY parallel estimate (~1.2 us/tok/layer)

    # All-reduce (72 ARs per chunk: 28 X1 of M*(3072+768), 12 X1 of M*3072, 32 X2 of M*3072):
    # Total floats reduced per chunk = M * (28*3840 + 44*3072) = M * 242,688 floats!
    # Wait: each rank pushes to 2 peers; card 45 (x8) sends 2 copies over its x8 uplink (6.85 GB/s) AND receives 2 copies!
    # Full duplex PCIe: egress = 2 * payload_bytes / 6.85 GB/s!
    ar_floats = M * (28 * (D + LAT) + (12 + 32) * D)
    ar_fp32_ms = (72 * BAR0_LAT_US * 1e-3) + (2 * ar_floats * 4 / BAR0_BW_REAL * 1e3)
    ar_fp16_ms = (72 * BAR0_LAT_US * 1e-3) + (2 * ar_floats * 2 / BAR0_BW_REAL * 1e3)

    # Sparse Attention (8 layers, ctx=2048):
    # Per token: KV read (2048 * 528 B = 1.08 MB) if unbatched; if Flash-batched across M tokens, KV read ONCE per M tokens = 1.08 MB / 672 GB/s = 1.6 us!
    # Compute: M * 2048 * 6 * 256 * 2 (QK + PV) = M * 6.29M MACs/layer * 8 = M * 50.3M MACs -> negligible (<0.2 ms at M=32)!
    # Indexer (when ctx > 2048, e.g. 8000): score M * 8000 * 4 * 128 MACs/layer * 8 = M * 32.8M MACs; select top-2048!
    attn_ms = 0.015 * M * N_SATTN / 4  # rough estimate for batched FA2 at ctx<=2048

    # Total optimistic lower bound (assuming HBM & compute partially overlap -> max(HBM, DP4A) + GDP_opt + AR_fp16 + Attn)
    # Wait: in a layer, trunk GEMM + MoE are separate from GDP_recur and AR, though MoE overlaps with GDP_recur!
    # Because routed MoE runs in PARALLEL with GDP mixer (shortcut_moe_pos1=True)!!
    # WAIT A SECOND! Routed MoE runs in parallel with GDP! Let's sum conservatively first:
    total_ms = max(hbm_ms, dp4a_ms) + gdp_recur_opt_ms + ar_fp16_ms + attn_ms
    tps = M / (total_ms * 1e-3)
    print(f"{M:4d} {eu:6.1f} {trunk_gb:7.2f} {exp_gb:6.2f} {tot_gb:6.2f} | {hbm_ms:6.2f} {dp4a_ms:7.2f} {gdp_recur_opt_ms:6.2f} {ar_fp32_ms:7.2f} {ar_fp16_ms:7.2f} {attn_ms:5.2f} | {total_ms:7.2f} {tps:7.0f}")

print("\n=== Note on current engine bottlenecks at M=32 (why it's ~150-350 tok/s today) ===")
print(f"  Current GDP recur (1 WG/head = 8 WGs on 60 CUs!): {32*0.0054*32:.2f} ms/chunk (5.53 ms!)")
print(f"  Current AR FP32 + 16k chunking (3072*32=98k -> 6 AR launches per X1/X2!): 72 * 6 = 432 AR launches!")
print(f"  Current per-block host flush() when M>4: 40 host roundtrips per chunk!")
print(f"  Current MoE kItemTok=4 with NO prefetch when ntok>1 + nchunk=4 + 320 WGs/item grid!")
print(f"  Current router FmvKA: grid=(128, M) -> streams 88 MB BF16 router M=32 TIMES (2.8 GB!) instead of GEMM!")
print(f"  Current s.h2 -> vj_m5n_act -> quant -> gemm: separate act & quant launches!")
print(f"  Current embed: M separate 1-token embed launches per chunk!")
print(f"  Current sparse attn: unbatched 1-token-per-WG attn_chunk (reads 1MB KV M=32 times!) + idx_select 1-WG/tok!")
print(f"  Current MTP append: CPU host RMSNorm + CPU embed_row + H2D memcpy + host flush per chunk!")
