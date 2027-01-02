#!/usr/bin/env python3
"""
Qwen4-35B-A3B on 3x AMD MI50 (gfx906): Performance & Memory Forecast.
Compares:
  1) 1 card (ranks=1)
  2) 3 cards Tensor Parallel (TP=3)
  3) 3 cards Layer Pipeline (PP=3)
  4) 3 independent copies (DP=3 = 3 x ranks=1)
Across:
  - 1 chat (raw & MTP), 4, 8, 12, 16, 24 chats
  - Formats: (Q8_g32 dense + Q4_g32 experts) and (Q4_g32 dense + Q4_g32 experts)
  - Prefill: 512, 2048, 8000 tokens
"""
import json, math

# Hardware constants (from 3x_mi50_gfx906.json + measured updates in m5n COMMON.md)
VRAM_CEIL_GB = 32.427          # 30.2 GiB
HBM_BW_GBS = 840.0             # measured per card
EFF_STREAM = 0.85              # realistic streaming GEMV HBM efficiency (714 GB/s)
EFF_MOE = 0.80                 # realistic MoE HBM efficiency (672 GB/s, matches m5n UPDATE 39: 670 GB/s)
EFF_GEMM_BW = 0.85
PEAK_DP4A_TOPS = 53.6          # per card, int8 dp4a
PEAK_FP16_TFLOPS = 26.8
EFF_GEMM_COMPUTE = 0.45        # realistic gfx906 GEMM utilization (no MFMA)
LAUNCH_US = 4.2                # AQL stage/barrier overhead per kernel launch (measured ~4.0-4.5 us)
BAR0_SYNC_US = 11.5            # measured m5n BAR0 AR sync for 1 row (10.8-12.8 us)
BAR0_BW_MIN_GBS = 6.85         # measured x8 link to card 45 (COMMON.md UPDATE 14)

# Model dimensions (Qwen4-35B-A3B, verified from config.json & bf16_tensors.json)
D = 2048
HC = 4
HC_DIM = D * HC                # 8192
HC_LR = 256
N_LAYERS = 40
N_LIN = 30
N_FULL = 10
N_EXP = 256
TOP_K = 8
FF_EXP = 512
FF_SH = 512
VOCAB = 248320

# Exact active elements read per token (M=1)
# Per linear layer:
#   HC_attn: down(256*8192) + inject(4*8192) + up(8192*256) = 4.227M
#   lin_attn: qkv(8192*2048) + z(4096*2048) + a(32*2048) + b(32*2048) + out(2048*4096) = 33.686M
#   HC_ffn: 4.227M
#   router(256*2048) = 0.524M
#   shared_exp: (512+512+512)*2048 = 3.146M
#   active_experts (8): 8 * 3 * 512 * 2048 = 25.166M
#   SSM state R+W: 32 * 128 * 128 * 4B * 2 = 4.194 MB per token per layer! (IMPORTANT!)
LIN_MIX_ELEMS = (8192 + 4096 + 32 + 32) * D + D * 4096   # 33,685,504
FULL_MIX_ELEMS = (8192 + 512 + 512 + 4096) * D + 640 * D # 28,573,696 (incl indexer qk_proj 640*2048)
HC_SITE_ELEMS = (HC_LR + HC) * HC_DIM + HC_DIM * HC_LR   # 4,227,072
HC_HEAD_ELEMS = HC_LR * HC_DIM + HC_DIM * HC_LR          # 4,194,304
ROUTER_ELEMS = N_EXP * D                                 # 524,288
SHARED_ELEMS = 3 * FF_SH * D                             # 3,145,728
EXP1_ELEMS = 3 * FF_EXP * D                              # 3,145,728 (per expert)
PLE_PROJ_ELEMS = (8192 + 2048) * D                       # 20,971,520 (layer 2 only)
HEAD_ELEMS = VOCAB * D                                   # 508,559,360

TOTAL_DENSE_ELEMS_ACTIVE = (
    N_LIN * LIN_MIX_ELEMS
    + N_FULL * FULL_MIX_ELEMS
    + 2 * N_LAYERS * HC_SITE_ELEMS
    + HC_HEAD_ELEMS
    + N_LAYERS * SHARED_ELEMS
    + PLE_PROJ_ELEMS
    + HEAD_ELEMS
)
TOTAL_ROUTER_ELEMS_ACTIVE = N_LAYERS * ROUTER_ELEMS
TOTAL_EXP_ELEMS_STORAGE = (N_LAYERS + 1) * N_EXP * EXP1_ELEMS  # incl MTP

# Bytes per elem
BPE = {
    "q8_g32": 34.0 / 32.0,    # 1.0625 B (32 int8 + fp16 scale)
    "q4_g32": 18.0 / 32.0,    # 0.5625 B (16 packed int4 + fp16 scale)
    "bf16":   2.0,
}

def expected_unique_experts(B, E=256, K=8):
    """Expected unique experts activated across B tokens (uniform routing)."""
    p_not_picked = (1.0 - K / E) ** B
    return E * (1.0 - p_not_picked)

def vram_footprint_gb(dense_fmt, exp_fmt, ranks_tp=1, pp_stages=1, tok_embd_on_gpu=True):
    bd = BPE[dense_fmt]
    be = BPE[exp_fmt]
    # Total weights (trunk + MTP)
    dense_total = TOTAL_DENSE_ELEMS_ACTIVE + (FULL_MIX_ELEMS + 2*HC_SITE_ELEMS + HC_HEAD_ELEMS + SHARED_ELEMS + 2*D*D)
    router_total = (N_LAYERS + 1) * ROUTER_ELEMS
    embd = HEAD_ELEMS if tok_embd_on_gpu else 0
    w_dense = (dense_total * bd + router_total * 2.0 + embd * bd) / 1e9
    w_exp = (TOTAL_EXP_ELEMS_STORAGE * be) / 1e9
    if pp_stages > 1:
        # Worst stage (say 14 layers + head)
        return (w_dense + w_exp) / pp_stages + 0.6
    # Under TP=3: HC_norm/router replicated (~0.08 GB), rest split by ranks_tp
    if ranks_tp > 1:
        return (w_dense - 0.1) / ranks_tp + 0.1 + w_exp / ranks_tp
    return w_dense + w_exp

def decode_step_forecast(mode, dense_fmt, exp_fmt, B_total, seq_len=2048):
    """
    Returns dict with per-card bytes, launches, exchanges, time_ms, tok_s_per_chat, tok_s_total.
    mode in {'1card', 'tp3', 'pp3', 'dp3'}
    B_total: total active chats across all cards used in the mode.
    """
    bd = BPE[dense_fmt]
    be = BPE[exp_fmt]

    if mode == "dp3":
        # 3 independent copies, each running B_card = ceil(B_total / 3) chats
        # For B_total=1, only 1 card is busy (same latency as 1card)
        B_card = max(1, math.ceil(B_total / 3))
        res1 = decode_step_forecast("1card", dense_fmt, exp_fmt, B_card, seq_len)
        active_cards = min(3, B_total)
        # Total throughput when all 3 cards run independent chats
        total_tok_s = (B_total / (res1["step_ms"] / 1000.0))
        return {
            **res1,
            "mode": "dp3",
            "B_total": B_total,
            "B_card": B_card,
            "tok_s_per_chat": 1000.0 / res1["step_ms"],
            "tok_s_total": total_tok_s,
        }

    B = B_total
    # Unique experts per layer (with realistic routing skew ~0.88x uniform, or uniform worst-case)
    # Use uniform worst-case for conservative forecast!
    u_exp = expected_unique_experts(B)
    # SSM state R+W per token per linear layer: 32*128*128*4B * 2 = 4.194 MB
    ssm_state_bytes_all = N_LIN * B * (32 * 128 * 128 * 4 * 2)
    # Full attn KV read per token per full layer (capped at indexer_budget=2048)
    eff_kv = min(seq_len, 2048)
    kv_bytes_all = N_FULL * B * (eff_kv * 2 * 256 * 2 * 2 + (seq_len / 4) * 128 * 2)

    if mode == "1card":
        ranks = 1
        dense_bytes = TOTAL_DENSE_ELEMS_ACTIVE * bd + TOTAL_ROUTER_ELEMS_ACTIVE * 2.0
        exp_bytes = N_LAYERS * u_exp * EXP1_ELEMS * be
        state_bytes = ssm_state_bytes_all + kv_bytes_all
        # Launches with merged stage kernels (no AR!):
        # Per linear layer (30):
        #   1) hc_attn_mix (norm+down+silu+up+gate_mean + inject) -> 2 launches (down_inject, up_gate)
        #   2) lin_qkvz_ba (fused GEMV) + conv1d_gdn_norm -> 2 launches
        #   3) lin_out + hc_combine + hc_ffn_down_inject -> 2 launches
        #   4) hc_ffn_up_gate + router + shared_up + moe_up -> 2 launches
        #   5) moe_down + shared_down + hc_combine -> 2 launches
        # ~9 launches/layer * 40 + head/embed/ple (~10) = ~370 launches (with smart fusion ~280-320)
        launches = 320
        exchanges = 0
        exchange_us = 0.0
    elif mode == "tp3":
        ranks = 3
        # Dense weights split across 3 cards (except tiny router/hc_norm)
        # Note: HC_down/up can be sharded on 8192 -> 2730/2730/2732, or replicated if small,
        # wait: if HC residual stays sharded across 3 cards? No, RMSNorm per stream [2048] is across D=2048.
        # If sharded by stream or by hidden dim:
        # Splitting linear_attn by v_heads (11/11/10 -> max 11/32 = 0.344 of layer),
        # Splitting full_attn by Q heads (6/5/5 -> max 6/16 = 0.375; KV heads = 2 so KV is REPLICATED on all 3 cards!),
        # Splitting experts by intermediate dim FF=512 (192/160/160 -> max 192/512 = 0.375, or by expert count 256/3),
        # Splitting lm_head by vocab (248320/3 = 82774).
        # Worst-rank load factor due to non-divisible head counts (16 Q heads, 32 V heads, 2 KV heads): ~0.36x!
        tp_frac = 0.365
        dense_bytes = TOTAL_DENSE_ELEMS_ACTIVE * bd * tp_frac + TOTAL_ROUTER_ELEMS_ACTIVE * 2.0
        exp_bytes = N_LAYERS * u_exp * EXP1_ELEMS * be * (192.0 / 512.0)
        state_bytes = ssm_state_bytes_all * (11.0 / 32.0) + kv_bytes_all  # KV replicated since n_kv=2!
        # Launches: ~360 (slightly more due to AR boundaries)
        launches = 360
        # Exchanges: 2 all-reduces per layer (after mixer out_proj, after MoE+shared down_proj) + 1 argmax = 81
        # Wait: if HC_down/up is also sharded, that adds 80 more ARs -> terrible! So HC_down/up is replicated OR sharded on rank 256 with AR.
        # Better: keep HC replicated (or shard output 8192? No, 8192 needs no AR if HC_down is replicated? Wait: HC_down is 256*8192 = 2M per site * 80 = 160M -> 56M/card if sharded with AR, or 160M replicated).
        # Even with ONLY 2 ARs per layer (80 + 1 = 81 ARs) and HC replicated (which adds 0.34G * bd * 2/3 extra bytes!):
        # Wait: let's check HC sharded on K=8192 vs replicated:
        #   Replicated HC: 0.34G * bd = 360 MB extra read/card -> +0.50 ms.
        #   Sharded HC_down (256*8192 -> 256 floats AR): 80 extra ARs * 11.5 us = +0.92 ms!
        # So replicating HC (or sharding HC_up across 4 streams) saves time vs 80 ARs!
        # Actually, wait: HC_up is [8192, 256], if we shard the 4 streams? No, we need mean over 4 streams -> needs AR.
        # So best TP=3 has 81 ARs, payload per AR = B * D * 2 bytes (fp16) = B * 4096 bytes.
        exchanges = 81
        # Each AR sends payload to 2 peers over PCIe; x8 bottleneck card 45 sees 2 * payload at 6.85 GB/s
        payload_bytes = B * D * 2  # fp16
        # Measured DS41: 12.8 us at 1 row, 111 us at 12 rows!
        # Model: BAR0_SYNC_US + (2 * payload_bytes) / (BAR0_BW_MIN_GBS * 1e3) [us], plus ring overhead for multi-row
        ar_per_us = BAR0_SYNC_US + (2.0 * payload_bytes) / (BAR0_BW_MIN_GBS * 1e3) * 3.5  # matches 12.8us@1, ~110us@12 for D=7168; for D=2048 ~35us@12
        # Actually calibrate directly to DS41 measured (D=7168: 12.8us@1, 111us@12 => slope = 8.9 us/row for 7168 fp16 = 14KB/row => 1.57 GB/s effective per row!)
        # For D=2048 (4KB/row fp16): slope = 8.9 * (2048/7168) = 2.55 us/row
        ar_per_us = BAR0_SYNC_US + (B - 1) * 2.55
        exchange_us = exchanges * ar_per_us
    elif mode == "pp3":
        ranks = 3
        # 3-stage pipeline: 13 + 14 + 13 layers, worst stage = 14 layers + head?
        # Balance: stage 0 = 15 layers, stage 1 = 15 layers, stage 2 = 10 layers + head (~equal bytes)
        # For B=1: pipeline cannot hide latency! Total step time = sum of all 3 stages + 3 P2P handoffs!
        # For B >= 3: microbatching (3 microbatches of B/3 chats) overlaps stages!
        # Each microbatch still reads ALL dense weights on each stage! (3x dense weight reads if 3 microbatches!)
        # Wait: if you split B into 3 microbatches, each card runs 3 microbatches sequentially -> reads dense weights 3 times!
        # So for PP=3 with microbatching m=3:
        #   dense reads per stage per full batch B = 3 * (dense_stage) = ~1.0x total model dense bytes!
        #   expert reads per stage per full batch B = 3 * u_exp(B/3) * exp_stage!
        #   P2P handoffs: 3 per microbatch -> 3 * (10 us + (B/3)*8192*2B / 6.85GB/s)
        if B == 1:
            # No pipeline parallelism possible for 1 chat!
            r1 = decode_step_forecast("1card", dense_fmt, exp_fmt, 1, seq_len)
            r1["mode"] = "pp3"
            r1["exchanges"] = 3
            r1["exchange_us"] = 3 * (12.0 + 16384 / (6.85 * 1e3))
            r1["step_ms"] += r1["exchange_us"] / 1000.0
            r1["tok_s_per_chat"] = 1000.0 / r1["step_ms"]
            r1["tok_s_total"] = r1["tok_s_per_chat"]
            return r1
        # With microbatching: split B into 3 microbatches of B_mb = ceil(B/3)
        B_mb = math.ceil(B / 3)
        u_exp_mb = expected_unique_experts(B_mb)
        # Stage time for 1 microbatch (1/3 of model), executed 3 times per full batch step
        # Wait: in steady state, 3 microbatches are in flight simultaneously across the 3 stages,
        # so 1 full batch of B chats finishes every 3 * T_stage_mb!
        dense_stage = (TOTAL_DENSE_ELEMS_ACTIVE * bd + TOTAL_ROUTER_ELEMS_ACTIVE * 2.0) / 3.0
        exp_stage = (N_LAYERS / 3.0) * u_exp_mb * EXP1_ELEMS * be
        state_stage = (N_LIN / 3.0) * B_mb * (32 * 128 * 128 * 4 * 2) + (N_FULL / 3.0) * B_mb * (eff_kv * 2 * 256 * 2 * 2)
        dense_bytes = 3 * dense_stage
        exp_bytes = 3 * exp_stage
        state_bytes = 3 * state_stage
        launches = 3 * (320 // 3)
        exchanges = 3
        # P2P sends res_hc [B_mb, 8192] fp16 = B_mb * 16 KB
        exchange_us = 3 * (12.0 + B_mb * 16384 / (BAR0_BW_MIN_GBS * 1e3))

    # Compute FLOPs time (for large B, check compute bound!)
    # Total MACs per token: 2 * (dense_active + 8*40*EXP1) = 2 * 3.30e9 = 6.60 GFLOP/tok
    flops_card = B * 2.0 * (TOTAL_DENSE_ELEMS_ACTIVE + N_LAYERS * TOP_K * EXP1_ELEMS) / (1 if mode == "1card" else 3)
    compute_ms = flops_card / (PEAK_DP4A_TOPS * 1e12 * EFF_GEMM_COMPUTE) * 1000.0

    bw_dense_ms = (dense_bytes / 1e9) / (HBM_BW_GBS * EFF_STREAM) * 1000.0
    bw_exp_ms = (exp_bytes / 1e9) / (HBM_BW_GBS * EFF_MOE) * 1000.0
    bw_state_ms = (state_bytes / 1e9) / (HBM_BW_GBS * 0.85) * 1000.0
    bw_ms = bw_dense_ms + bw_exp_ms + bw_state_ms

    launch_ms = (launches * LAUNCH_US) / 1000.0
    exch_ms = exchange_us / 1000.0

    # Roofline: max(bw_ms, compute_ms) + launch_ms + exch_ms
    # (For small B, clearly BW-bound; for B>=16 dense GEMMs start approaching compute)
    kernel_ms = max(bw_ms, compute_ms)
    step_ms = kernel_ms + launch_ms + exch_ms

    return {
        "mode": mode,
        "B_total": B_total,
        "B_card": B_total,
        "dense_gb": dense_bytes / 1e9,
        "exp_gb": exp_bytes / 1e9,
        "state_gb": state_bytes / 1e9,
        "total_gb": (dense_bytes + exp_bytes + state_bytes) / 1e9,
        "launches": launches,
        "exchanges": exchanges,
        "bw_ms": bw_ms,
        "compute_ms": compute_ms,
        "launch_ms": launch_ms,
        "exch_ms": exch_ms,
        "step_ms": step_ms,
        "tok_s_per_chat": 1000.0 / step_ms,
        "tok_s_total": B_total * (1000.0 / step_ms),
    }

print("=== VRAM FOOTPRINT PER CARD (GB, ceiling = 32.43 GB / 30.2 GiB) ===")
for dfmt, efmt in [("q8_g32", "q4_g32"), ("q4_g32", "q4_g32"), ("q8_g32", "q8_g32")]:
    v1 = vram_footprint_gb(dfmt, efmt, ranks_tp=1)
    v3 = vram_footprint_gb(dfmt, efmt, ranks_tp=3)
    vp = vram_footprint_gb(dfmt, efmt, pp_stages=3)
    print(f"  {dfmt:6s} dense + {efmt:6s} exp:  1-card/DP3 = {v1:5.2f} GB ({'FITS' if v1 < 28 else 'NO FIT'})  |  TP=3 = {v3:5.2f} GB  |  PP=3 = {vp:5.2f} GB")

print("\n=== DECODE FORECAST: Q8_g32 dense + Q4_g32 experts (seq_len=2048) ===")
print(f"{'Mode':6s} {'Chats':>5s} {'GB/crd':>7s} {'Lnch':>5s} {'Exch':>4s} | {'BWms':>6s} {'Cmpms':>6s} {'Lncms':>5s} {'Excms':>5s} | {'Stepms':>7s} {'tok/s/ch':>9s} {'TOTAL tok/s':>11s}")
print("-" * 98)
for B in [1, 4, 8, 12, 16, 24]:
    for mode in ["1card", "tp3", "pp3", "dp3"]:
        r = decode_step_forecast(mode, "q8_g32", "q4_g32", B)
        print(f"{mode:6s} {B:5d} {r['total_gb']:7.2f} {r['launches']:5d} {r['exchanges']:4d} | "
              f"{r['bw_ms']:6.2f} {r['compute_ms']:6.2f} {r['launch_ms']:5.2f} {r['exch_ms']:5.2f} | "
              f"{r['step_ms']:7.2f} {r['tok_s_per_chat']:9.1f} {r['tok_s_total']:11.1f}")
    print("-" * 98)

print("\n=== DECODE FORECAST: Q4_g32 dense + Q4_g32 experts (seq_len=2048) ===")
print(f"{'Mode':6s} {'Chats':>5s} {'GB/crd':>7s} {'Lnch':>5s} {'Exch':>4s} | {'BWms':>6s} {'Cmpms':>6s} {'Lncms':>5s} {'Excms':>5s} | {'Stepms':>7s} {'tok/s/ch':>9s} {'TOTAL tok/s':>11s}")
print("-" * 98)
for B in [1, 4, 8, 12, 16, 24]:
    for mode in ["1card", "tp3", "pp3", "dp3"]:
        r = decode_step_forecast(mode, "q4_g32", "q4_g32", B)
        print(f"{mode:6s} {B:5d} {r['total_gb']:7.2f} {r['launches']:5d} {r['exchanges']:4d} | "
              f"{r['bw_ms']:6.2f} {r['compute_ms']:6.2f} {r['launch_ms']:5.2f} {r['exch_ms']:5.2f} | "
              f"{r['step_ms']:7.2f} {r['tok_s_per_chat']:9.1f} {r['tok_s_total']:11.1f}")
    print("-" * 98)
