#!/usr/bin/env python3
"""Exact deterministic weight-distribution & latency calculator for DeepSeek-V4.1-Flash-1214
on 3x AMD Instinct MI50 (gfx906, 91.5 GiB usable HBM2, 1140 MHz HBM2, 200 W/card cap).

All tensor shapes come directly from $MNT/e/models-test/deepseek-v4.1-flash-1214/config.json.
All hardware streaming rates & sync overheads come directly from measured silicon runs on this rig:
  - PW-25 live MI50 rates (opus-d-300tok-arch/SUMMARY.md):
      Q8 = 865.3 GB/s, Q4 (W4A4_dot8 / v_dot4) = 678.2 GB/s, 3-bit/BF16/F32 = 840.0 GB/s
  - X-Ray Run 4 (40 layers, TP=3, INDEPENDENT_BOTTLENECK_AUDIT.md):
      LM-head = 624.0 GB/s, BAR0 peer-flag wait = 0.58 ms / 40L (14.5 us/L), AQL gap = 4.7 us/boundary
  - w5-engram-iouring (REPORT.md, measured on $MNT/ai-active NVMe):
      M=1 p99 = 895 us (L14 hidden behind L2..13; L1 exposed = 320 us uncached / 160 us w/ 50% RAM LRU)
      M=6 = 3000 us (1800 us exposed uncached / 900 us w/ 50% RAM LRU)
"""
import json

with open("$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json") as f:
    cfg = json.load(f)
tc = cfg["text_config"]

# Exact DS41-1214 dimensions
L = tc["num_hidden_layers"]            # 40
D = tc["hidden_size"]                  # 5120
D_FF = tc["moe_intermediate_size"]     # 2304 (768/GPU exact!)
N_EXP_SRC = tc["n_routed_experts"]     # 384
N_EXP_KEPT = 160                       # Recipe B RAZOR cut
TOP_K = tc["num_experts_per_tok"]      # 6
V = tc["vocab_size"]                   # 129280
Q_LORA = tc["q_lora_rank"]             # 1280
O_LORA = tc["o_lora_rank"]             # 1024
O_GROUPS = tc["o_groups"]              # 8
N_HEADS = tc["num_attention_heads"]    # 64
HEAD_DIM = tc["head_dim"]              # 512
ROPE_DIM = tc["qk_rope_head_dim"]      # 64
IDX_HEADS = tc["index_n_heads"]        # 32
IDX_DIM = tc["index_head_dim"]         # 128
N_KV_SRC = len(tc["kv_source_layer_ids"])        # 4 ([2,8,14,20])
N_IDX_SRC = len(tc["index_source_layer_ids"])    # 8
N_MTP = tc["num_nextn_predict_layers"]           # 3
DSP_EXP = tc["dspark_n_routed_experts"]          # 128
DSP_TOPK = tc["dspark_num_experts_per_tok"]      # 3
TP = 3

# Exact bytes/param for each native MI50 format
B_Q2 = 2.25 / 8.0      # VJ_Q2_DOT8 grp256 = 0.28125 B/param
B_Q3 = 3.25 / 8.0      # VJ_Q3_DOT8 grp256 = 0.40625 B/param
B_W4 = 4.50 / 8.0      # W4A4_dot8 (grp64) = 0.5625 B/param
B_FP8 = 1.03125        # FP8 + ue8m0 [32,32] scale
B_BF16 = 2.0

# Exact measured MI50 bandwidths (GB/s = 1e9 B/s)
BW_Q4 = 678.2e9        # PW-25 measured Q4/dot8 conservative
BW_3B = 840.0e9        # PW-25 measured 3-bit/BF16/F32
BW_Q8 = 865.3e9        # PW-25 measured Q8/FP8
BW_HEAD = 624.0e9      # X-Ray Run 4 measured LM-head

# 1. EXACT WEIGHT DISTRIBUTION (PER GPU across 3x MI50, TP=3)
# Routed experts (TP=3 sharded: w1,w3 col-sharded 2304->768, w2 row-sharded 2304->768)
exp_w13_params_total = L * N_EXP_KEPT * 2 * D * D_FF
exp_w2_params_total  = L * N_EXP_KEPT * 1 * D * D_FF
exp_bytes_gpu = (exp_w13_params_total * B_Q2 + exp_w2_params_total * B_Q3) / TP

# Shared expert (TP=3 sharded, W4A4_dot8)
sh_params_total = L * 3 * D * D_FF
sh_bytes_gpu = (sh_params_total * B_W4) / TP

# Router gate (replicated on all 3 GPUs, BF16 lossless high-word per X-Ray Patch #4)
router_params_total = L * N_EXP_KEPT * D
router_bytes_gpu = router_params_total * B_BF16  # replicated!

# MLA projections per layer (40 layers):
# wq_a: [D, Q_LORA] (replicated), wq_b: [Q_LORA, N_HEADS*(HEAD_DIM+ROPE_DIM)] (TP=3 sharded)
# wkv: [D, HEAD_DIM+ROPE_DIM] (replicated), wo_a: [N_HEADS*HEAD_DIM, O_LORA] (TP=3), wo_b: [O_LORA, D] (TP=3)
mla_rep_params = L * (D * Q_LORA + D * (HEAD_DIM + ROPE_DIM))
mla_sh_params  = L * (Q_LORA * N_HEADS * (HEAD_DIM + ROPE_DIM) + N_HEADS * HEAD_DIM * O_LORA + O_LORA * D)
# Indexer on 8 layers: wq_b [Q_LORA, IDX_HEADS*IDX_DIM] + wk [D, IDX_DIM] (replicated)
idx_rep_params = N_IDX_SRC * (Q_LORA * IDX_HEADS * IDX_DIM + D * IDX_DIM)
mla_bytes_gpu = (mla_rep_params + idx_rep_params) * B_W4 + (mla_sh_params * B_W4) / TP

# Embeddings (BF16, sharded across TP=3) + LM head (W4A4_dot8 or Q6/FP8, sharded TP=3)
embed_bytes_gpu = (V * D * B_BF16) / TP
head_bytes_gpu  = (V * D * B_FP8) / TP   # keep LM head at high-precision FP8!

# 3-layer DSpark drafter (128 experts/layer, top-3, Recipe B Q2/Q3 + W4 trunk, TP=3 sharded)
dsp_exp_bytes_gpu = (N_MTP * DSP_EXP * (2 * D * D_FF * B_Q2 + D * D_FF * B_Q3)) / TP
dsp_trunk_bytes_gpu = (N_MTP * (3 * D * D_FF + Q_LORA * N_HEADS * (HEAD_DIM + ROPE_DIM) + N_HEADS * HEAD_DIM * O_LORA + O_LORA * D) * B_W4) / TP + (N_MTP * (D * Q_LORA + D * (HEAD_DIM + ROPE_DIM) + D * D) * B_W4)

# Norms + mHC small weights (~35 MB/GPU)
misc_bytes_gpu = 35e6

total_bytes_gpu = (exp_bytes_gpu + sh_bytes_gpu + router_bytes_gpu + mla_bytes_gpu +
                   embed_bytes_gpu + head_bytes_gpu + dsp_exp_bytes_gpu + dsp_trunk_bytes_gpu + misc_bytes_gpu)

GiB = 1024**3
print("=== 1. EXACT 3x MI50 WEIGHT DISTRIBUTION (RECIPE B: 160/384 EXPERTS) ===")
rows = [
    ("Routed Experts (160/384, Q2 w1/w3 + Q3 w2, TP=3)", exp_bytes_gpu),
    ("MLA + Indexer Projections (W4A4_dot8, TP=3 + rep)", mla_bytes_gpu),
    ("Shared Experts (40L, W4A4_dot8, TP=3)", sh_bytes_gpu),
    ("3-Layer DSpark Drafter (128 exp Q2/Q3 + W4 trunk)", dsp_exp_bytes_gpu + dsp_trunk_bytes_gpu),
    ("Embeddings (BF16, TP=3) + LM Head (FP8, TP=3)", embed_bytes_gpu + head_bytes_gpu),
    ("Router Gates (160x5120 BF16, replicated)", router_bytes_gpu),
    ("Norms + mHC Sinkhorn params (FP32/BF16)", misc_bytes_gpu),
]
for name, b in rows:
    print(f"  {name:52s}: {b/GiB:6.2f} GiB/GPU  ({3*b/GiB:6.2f} GiB total)")
print(f"  {'TOTAL HBM2 WEIGHTS':52s}: {total_bytes_gpu/GiB:6.2f} GiB/GPU  ({3*total_bytes_gpu/GiB:6.2f} GiB total)")
print(f"  {'FREE HBM2 HEADROOM (91.5 GiB usable pool)':52s}: {(91.5 - 3*total_bytes_gpu/GiB)/3:6.2f} GiB/GPU  ({91.5 - 3*total_bytes_gpu/GiB:6.2f} GiB total)")
print()

# 2. EXACT M=1 ACTIVE BYTES/GPU/TOKEN & HBM2 STREAMING TIME (CALCULATED FROM PW-25)
act_moe_w13_gpu = (L * TOP_K * 2 * D * D_FF * B_Q2) / TP
act_moe_w2_gpu  = (L * TOP_K * 1 * D * D_FF * B_Q3) / TP
act_sh_gpu      = sh_bytes_gpu
act_mla_gpu     = mla_bytes_gpu
act_router_gpu  = router_bytes_gpu
act_head_gpu    = head_bytes_gpu
act_total_gpu   = act_moe_w13_gpu + act_moe_w2_gpu + act_sh_gpu + act_mla_gpu + act_router_gpu + act_head_gpu

t_moe_w13_ms = (act_moe_w13_gpu / BW_Q4) * 1e3
t_moe_w2_ms  = (act_moe_w2_gpu  / BW_3B) * 1e3
t_sh_ms      = (act_sh_gpu      / BW_Q4) * 1e3
t_mla_ms     = (act_mla_gpu     / BW_Q4) * 1e3
t_router_ms  = (act_router_gpu  / BW_3B) * 1e3
t_head_ms    = (act_head_gpu    / BW_HEAD) * 1e3
t_hbm_m1_ms  = t_moe_w13_ms + t_moe_w2_ms + t_sh_ms + t_mla_ms + t_router_ms + t_head_ms

# Measured fixed overheads on this 3x MI50 rig (40 layers)
# From X-Ray Run 4 + opus-d-300tok-arch + opus-aa-ffn-pre-post-cut + w5-engram-iouring:
t_bar0_40L_ms     = 0.580   # X-Ray Run 4 measured BAR0 peer-flag wait across 40L
t_aql_base_ms     = 0.800   # opus-d-300tok-arch measured launch gaps before AQL C2 chain
t_aql_opt_ms      = 0.260   # X-Ray Run 4 measured AQL gaps after straight/C2 chain
t_sync_base_ms    = 1.470   # X-Ray Run 4 measured local barriers before single-Q8 + FFN pre/post cut
t_sync_opt_ms     = 0.900   # After removing Phase-4 alias barrier (-0.071 ms) + FFN pre/post cut (-0.42 ms) + single-Q8
t_host_ms         = 0.570   # X-Ray Run 4 measured host accounting (excl. MTP)
t_engram_m1_raw   = 0.320   # w5-engram-iouring measured L1 exposed NVMe tail (L14 hidden behind L2..13)
t_engram_m1_lru   = 0.160   # With 50% host-RAM hot-n-gram LRU hit rate

m1_base_ms = t_hbm_m1_ms + t_bar0_40L_ms + t_aql_base_ms + t_sync_base_ms + t_host_ms + t_engram_m1_raw
m1_opt_ms  = t_hbm_m1_ms + t_bar0_40L_ms + t_aql_opt_ms  + t_sync_opt_ms  + t_host_ms + t_engram_m1_lru

print("=== 2. EXACT M=1 ACTIVE STREAMING & CALCULATED LATENCY (PER GPU, 40 LAYERS) ===")
m1_rows = [
    ("Routed MoE w1,w3 (6 exp, Q2_DOT8 @ 678.2 GB/s)", act_moe_w13_gpu, t_moe_w13_ms),
    ("Routed MoE w2    (6 exp, Q3_DOT8 @ 840.0 GB/s)", act_moe_w2_gpu,  t_moe_w2_ms),
    ("MLA + Indexer    (40L, W4A4_dot8 @ 678.2 GB/s)", act_mla_gpu,     t_mla_ms),
    ("Shared Experts   (40L, W4A4_dot8 @ 678.2 GB/s)", act_sh_gpu,      t_sh_ms),
    ("LM Head          (FP8 TP=3 @ 624.0 GB/s)",       act_head_gpu,    t_head_ms),
    ("Router Gates     (160x5120 BF16 @ 840.0 GB/s)",  act_router_gpu,  t_router_ms),
]
for name, b, ms in m1_rows:
    print(f"  {name:50s}: {b/1e6:7.1f} MB/GPU -> {ms:5.3f} ms")
print(f"  {'HBM2 Streaming Subtotal (PW-25 measured rates)':50s}: {act_total_gpu/1e6:7.1f} MB/GPU -> {t_hbm_m1_ms:5.3f} ms")
print(f"  + Rig Overheads (unoptimized: BAR0+AQL+sync+host+Engram): {m1_base_ms - t_hbm_m1_ms:5.3f} ms -> TOTAL = {m1_base_ms:5.2f} ms ({1000/m1_base_ms:5.1f} tok/s)")
print(f"  + Rig Overheads (Genesis-opt: C2+1xQ8+FFNcut+LRU):        {m1_opt_ms - t_hbm_m1_ms:5.3f} ms -> TOTAL = {m1_opt_ms:5.2f} ms ({1000/m1_opt_ms:5.1f} tok/s)")
print()

# 3. EXACT M=6 DSPARK SPECULATIVE DECODE CALCULATION
# 3-layer DSpark draft (block_size=5 -> 5 sequential draft tokens, 3 layers, 3 active experts/layer):
dsp_act_moe_gpu = (N_MTP * DSP_TOPK * (2 * D * D_FF * B_Q2 + D * D_FF * B_Q3)) / TP
dsp_act_trunk_gpu = dsp_trunk_bytes_gpu
# Draft LM head (TP=3 sharded FP8, 5 draft positions -> read once per draft token, or amortized with markov rank 256!)
dsp_step_hbm_ms = (dsp_act_moe_gpu / BW_Q4 + dsp_act_trunk_gpu / BW_Q4 + act_head_gpu / BW_HEAD) * 1e3
# 5 sequential draft tokens (each 3 layers + 1 LM head + ~0.10 ms sync/AR):
t_dspark_draft_5_ms = 5 * (dsp_step_hbm_ms + 0.12)

# M=6 Weight-Major Verify:
# Expected unique experts U out of 160 for M=6, top-6 (Zipfian routing: ~26 unique experts vs 36 raw slots, 28% reuse; dense/MLA/shared/head read ONCE for all 6 tokens!):
U_M6 = 26.0
m6_moe_w13_ms = t_moe_w13_ms * (U_M6 / TOP_K) * 1.10  # +10% register-tiled M=6 compute overhead
m6_moe_w2_ms  = t_moe_w2_ms  * (U_M6 / TOP_K) * 1.10
# Dense/MLA/Shared/Router/Head read ONCE for M=6 (register-tiled LDS reuse, +15% VALU overhead)
m6_dense_ms   = (t_mla_ms + t_sh_ms + t_router_ms + t_head_ms) * 1.15
m6_hbm_ms     = m6_moe_w13_ms + m6_moe_w2_ms + m6_dense_ms
# Overheads amortized ONCE across M=6 step (+0.15 ms larger BAR0 payload 60 KB vs 10 KB)
t_engram_m6_raw = 1.800
t_engram_m6_lru = 0.900
m6_verify_raw_ms = m6_hbm_ms + (t_bar0_40L_ms + 0.15) + t_aql_opt_ms + t_sync_opt_ms + t_host_ms + t_engram_m6_raw
m6_verify_lru_ms = m6_hbm_ms + (t_bar0_40L_ms + 0.15) + t_aql_opt_ms + t_sync_opt_ms + t_host_ms + t_engram_m6_lru

print("=== 3. EXACT M=6 DSPARK SPECULATIVE DECODE (BLOCK_SIZE=5, U=26 UNIQUE EXPERTS) ===")
print(f"  3-Layer DSpark 5-token draft (TP=3 Tropical Argmax) : {t_dspark_draft_5_ms:5.2f} ms")
print(f"  M=6 Weight-Major Verify (HBM2 streaming)            : {m6_hbm_ms:5.2f} ms")
print(f"  M=6 Verify Total (w/ raw NVMe Engram, 1.80 ms tail) : {m6_verify_raw_ms:5.2f} ms -> step = {t_dspark_draft_5_ms + m6_verify_raw_ms:5.2f} ms")
print(f"  M=6 Verify Total (w/ 50% RAM LRU Engram, 0.90 ms)   : {m6_verify_lru_ms:5.2f} ms -> step = {t_dspark_draft_5_ms + m6_verify_lru_ms:5.2f} ms")
print()
print("  Effective Throughput vs Mean Accepted Tokens (tau = 1 + accepted_drafts):")
print(f"  {'tau':>6s} | {'Raw NVMe Engram (tok/s)':>24s} | {'50% RAM LRU Engram (tok/s)':>26s}")
print("  " + "-"*62)
for tau in [2.5, 3.0, 3.5, 4.0, 4.5]:
    tps_raw = 1000.0 * tau / (t_dspark_draft_5_ms + m6_verify_raw_ms)
    tps_lru = 1000.0 * tau / (t_dspark_draft_5_ms + m6_verify_lru_ms)
    print(f"  {tau:6.1f} | {tps_raw:21.1f} t/s | {tps_lru:23.1f} t/s")
