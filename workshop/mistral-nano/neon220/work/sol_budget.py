#!/usr/bin/env python3
"""Speed-of-Light mathematical model & bottleneck ranking for Mistral 5 Nano
(NemoChonk-Nano 95B A7B) RAW M=1 decode on 3x MI50 (gfx906).

Target: >= 220 tok/s (<= 4.545 ms / 4545 us per token) lossless on real weights.
Reads sealed hardware constants and exact GGUF tensor inventory from our private
copy of math_engine / neon forecast inputs.
"""
import json
from pathlib import Path

HW = json.loads(Path("/srv/dev-bulk/builds/m5n/neon220/work/math_engine/specs/hw/3x_mi50_gfx906.json").read_text())
BW_GBS = HW["min_gpu_hbm_bw_gbs"]  # 839.709 GB/s [measured]
BAR0_SYNC_US = HW["pcie_bar0"]["sync_overhead_us_per_allreduce"]  # 12.0 us [measured floor]
BAR0_LIVE_US = 12.80  # [measured G3 live silicon M=1 LL-BAR0]

# Exact per-token active critical-rank bytes [derived from gguf_tensors.tsv]
# With balanced sharding:
#   - GDP heads 8/8/8
#   - Expert & shared hidden 1376/1376/1344
#   - Sparse attn Q/O heads 5/5/6 (balances rank 2's lighter expert/shared!)
#   - Dense FFN 4096/4096/4096
#   - LM head 87392/87392/87360
#   - Latent up input-sharded 256/256/256 (rides shared-expert Collective X2, 0 extra colls!)
#   - Router gate lossless BF16 (verified native BF16 in official checkpoint headers.json;
#     engine checks bit-exactness (bits & 0xFFFF)==0 at load time!)

RANKS = [0, 1, 2]
EXPERT_HS = [1376, 1376, 1344]
SATTN_H = [5, 5, 6]
VOCAB = [87392, 87392, 87360]

def bytes_per_rank(bf16_router=True, shard_lat_up=True, ctx=2048):
    out = []
    for r in RANKS:
        # Q8_0 = 34/32 = 1.0625 B/param; MXFP4 = 17/32 = 0.53125 B/param
        q8 = 34.0 / 32.0
        mx = 17.0 / 32.0
        # 32 GDP blocks, 8 heads/rank:
        # proj: q(1024)+k(3072)+v(1536)+gate(512) = 6144 x 3072 Q8_0
        gdp_proj = 32 * (6144 * 3072 * q8)
        # alpha(8) + beta(24) = 32 x 3072 Q8_0
        gdp_ab = 32 * (32 * 3072 * q8)
        # wo: 3072 x 512 Q8_0
        gdp_wo = 32 * (3072 * 512 * q8)
        # conv1d weight F32: 5632 x 4 x 4 B; + conv state R+W + s_ring R+W (8*64*128*4*2)
        gdp_state = 32 * (5632 * 4 * 4 + 5632 * 4 * 4 + 8 * 64 * 128 * 4 * 2)
        # 8 Sparse Attn blocks:
        nh = SATTN_H[r]
        sattn_qo = 8 * (2 * nh * 256 * 3072 * q8)
        sattn_kv_idx = 8 * ((2 * 256 * 3072 + (512 + 128) * 3072) * q8 + 4 * 3072 * 4)
        # KV + indexer dynamic state at context ctx (up to 2048 attended)
        att_n = min(ctx, 2048)
        sattn_state = 8 * (att_n * 528 + (ctx * 132 if ctx > 2048 else 0))
        # 4 Dense FFN blocks: 4096 x 3072 x 2
        dense_ffn = 4 * (2 * 4096 * 3072 * q8)
        # 28 MoE blocks:
        hs = EXPERT_HS[r]
        routed = 28 * 10 * (2 * hs * 768 * mx)
        shared = 28 * (2 * hs * 3072 * q8)
        router = 28 * (512 * 3072 * (2.0 if bf16_router else 4.0))
        lat_down = 28 * (768 * 3072 * q8)
        lat_up = 28 * (3072 * (256 if shard_lat_up else 768) * q8)
        # LM head
        lm_head = VOCAB[r] * 3072 * q8
        # Norms/HC/biases
        norms = 1.60e6
        total = (gdp_proj + gdp_ab + gdp_wo + gdp_state + sattn_qo + sattn_kv_idx + sattn_state +
                 dense_ffn + routed + shared + router + lat_down + lat_up + lm_head + norms)
        out.append({
            "rank": r, "total_mb": total / 1e6,
            "gdp_proj_mb": gdp_proj / 1e6, "gdp_ab_mb": gdp_ab / 1e6,
            "gdp_wo_mb": gdp_wo / 1e6, "gdp_state_mb": gdp_state / 1e6,
            "sattn_qo_mb": sattn_qo / 1e6, "sattn_kv_idx_mb": sattn_kv_idx / 1e6,
            "sattn_state_mb": sattn_state / 1e6, "dense_ffn_mb": dense_ffn / 1e6,
            "routed_mb": routed / 1e6, "shared_mb": shared / 1e6,
            "router_mb": router / 1e6, "lat_down_mb": lat_down / 1e6,
            "lat_up_mb": lat_up / 1e6, "lm_head_mb": lm_head / 1e6,
        })
    return out

def main():
    for label, bf16, sh in [
        ("Baseline (F32 router, rep lat_up, 6/5/5)", False, False),
        ("Optimized Lossless (BF16 router, shard lat_up, 5/5/6)", True, True),
    ]:
        if not bf16:
            SATTN_H[:] = [6, 5, 5]
        else:
            SATTN_H[:] = [5, 5, 6]
        res = bytes_per_rank(bf16, sh, ctx=2048)
        worst = max(res, key=lambda x: x["total_mb"])
        print(f"=== {label} ===")
        for x in res:
            print(f"  rank {x['rank']}: {x['total_mb']:.2f} MB (HBM floor @ {BW_GBS:.1f} GB/s = {x['total_mb']/BW_GBS*1000:.1f} us)")
        print(f"  CRITICAL RANK {worst['rank']}: {worst['total_mb']:.2f} MB")

    # Detailed component time model for optimized engine (rank 0/1/2 balanced ~1965 MB)
    SATTN_H[:] = [5, 5, 6]
    r0 = bytes_per_rank(True, True, ctx=2048)[0]
    r2 = bytes_per_rank(True, True, ctx=2048)[2]
    crit = r0 if r0["total_mb"] >= r2["total_mb"] else r2

    # Realistic MI50 silicon efficiency targets calibrated against proven DS41 kernels:
    #   wo_a=687 GB/s (0.818), wo_b=747.5 GB/s (0.890), k7_gu=638-680 GB/s (0.76-0.81)
    #   G1 FP8=656.5 GB/s (0.782), pure stream=816 GB/s (0.972)
    scenarios = [
        ("Conservative (eta_q8=0.80, eta_moe=0.72, AR=12.8us, gap=2.0us)", 0.80, 0.72, 12.8, 2.0, 9.5, 22.0),
        ("Target       (eta_q8=0.85, eta_moe=0.78, AR=12.0us, gap=1.6us)", 0.85, 0.78, 12.0, 1.6, 8.0, 18.0),
        ("Stretch      (eta_q8=0.88, eta_moe=0.82, AR=11.0us, gap=1.3us)", 0.88, 0.82, 11.0, 1.3, 7.0, 15.0),
    ]
    print("\n=== Optimized 40-Layer 3x MI50 RAW M=1 Forecast (ctx=2048, Split-Phase Async BAR0) ===")
    for name, eq8, emoe, ar_us, gap_us, gdp_step_us, sattn_glue_us in scenarios:
        # HBM streaming components
        t_gdp_proj = (crit["gdp_proj_mb"] + crit["gdp_ab_mb"]) / (BW_GBS * eq8) * 1000.0
        t_gdp_step = 32 * gdp_step_us
        t_gdp_wo = crit["gdp_wo_mb"] / (BW_GBS * (eq8 * 0.80)) * 1000.0  # smaller 1.67 MB matrix
        t_sattn_mv = (crit["sattn_qo_mb"] + crit["sattn_kv_idx_mb"]) / (BW_GBS * (eq8 * 0.88)) * 1000.0
        t_sattn_glue = 8 * sattn_glue_us
        t_dense = crit["dense_ffn_mb"] / (BW_GBS * eq8) * 1000.0
        t_router = crit["router_mb"] / (BW_GBS * eq8) * 1000.0 + 28 * 2.5  # BF16 gemv + fast topk
        t_lat_down = crit["lat_down_mb"] / (BW_GBS * (eq8 * 0.85)) * 1000.0
        t_routed = crit["routed_mb"] / (BW_GBS * emoe) * 1000.0
        t_shared_lat = (crit["shared_mb"] + crit["lat_up_mb"]) / (BW_GBS * (eq8 * 0.92)) * 1000.0
        t_lm_head = crit["lm_head_mb"] / (BW_GBS * min(0.90, eq8 + 0.03)) * 1000.0 + 3.0

        # Exposed BAR0 syncs:
        # 28 MoE X2 + 8 mixer-only + 8 dense-FFN = 44 exposed BAR0 ARs (with fused write_mix_quant = +2.0 us)
        # 28 MoE X1a (mixer) & X1b (latent): async push+recv hidden behind MoE & shared! (~3.5 us local work/blk)
        t_ar_exposed = 44 * (ar_us + 2.0)
        t_ar_hidden_local = 28 * 4.5  # push(mixer)+recv(mixer)+write_mix+push(lat)+recv(lat)+moe_norm
        # Serialized AQL barrier gaps (after fusions: ~260 barriers across 40 layers, VRAM kernargs)
        # Note: GDP proj(1)+step4(1)+wo(1)+push(1) + MoE: router//step4, up(1)+down(1)+redpush(1) + recv(1)+shup(1)+shdown(1)+recvlat(1)+latup(1)+ar2(1)
        # Count exact barriers:
        #   20 GDP+MoE blocks: ~9 barriers/blk = 180
        #   8 SAttn+MoE blocks: ~12 barriers/blk = 96
        #   8 GDP-only blocks: ~4 barriers/blk = 32
        #   4 GDP+Dense blocks: ~6 barriers/blk = 24
        #   Embed + head + argmax = 4
        #   Total = ~336 packets, ~280 serial barrier gaps (if router//step4 & lat_down//step4)
        #   Note: in Target/Stretch, fusing shared_down+lat_up or push into wo/down cuts gaps to ~220.
        n_gaps = 280 if eq8 <= 0.80 else (240 if eq8 <= 0.85 else 210)
        t_aql = n_gaps * gap_us

        # Overlap credit: in 20 GDP+MoE blocks, router+lat_down (~6-8 us) overlaps with 32-WG gdp_step4
        overlap_us = 20 * 4.0 if eq8 >= 0.85 else 20 * 2.5

        total_us = (t_gdp_proj + t_gdp_step + t_gdp_wo + t_sattn_mv + t_sattn_glue + t_dense +
                    t_router + t_lat_down + t_routed + t_shared_lat + t_lm_head +
                    t_ar_exposed + t_ar_hidden_local + t_aql - overlap_us)
        toks = 1e6 / total_us
        print(f"  {name}")
        print(f"    GDP={t_gdp_proj+t_gdp_step+t_gdp_wo:.0f}  SAttn={t_sattn_mv+t_sattn_glue:.0f}  Dense={t_dense:.0f}  "
              f"Router={t_router:.0f}  LatDn={t_lat_down:.0f}  MoE={t_routed:.0f}  Sh+LatUp={t_shared_lat:.0f}  "
              f"Head={t_lm_head:.0f}")
        print(f"    AR_exp={t_ar_exposed:.0f}  AR_hid_loc={t_ar_hidden_local:.0f}  AQL={t_aql:.0f}  Overlap=-{overlap_us:.0f}")
        print(f"    TOTAL = {total_us:.1f} us ({total_us/1000:.3f} ms)  ==>  {toks:.1f} tok/s  (goal >= 220.0 tok/s)")

if __name__ == "__main__":
    main()
