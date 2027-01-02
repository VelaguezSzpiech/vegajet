#!/usr/bin/env python3
"""Reproducible performance forecast for Mistral 5 Nano (NemoChonk-Nano 95B A7B)
on VegaJet (3x AMD Instinct MI50, gfx906, 32 GB HBM2, PCIe P2P, card 45 on x8).

Reads directly from:
  - inputs/gguf_tensors.tsv
  - inputs/gguf_metadata.json
  - inputs/params.json
  - math_engine/specs/hw/3x_mi50_gfx906.json

Every number in FORECAST.md is reproduced by this script.
All forecasts are MODEL outputs (derived/assumed from measured hardware constants),
never measured NemoChonk silicon results.
"""
import collections
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
HW_PATH = ROOT / "math_engine" / "specs" / "hw" / "3x_mi50_gfx906.json"

TYPE_NAME = {0: "F32", 8: "Q8_0", 39: "MXFP4"}


def load_data():
    rows = list(csv.DictReader((INPUTS / "gguf_tensors.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    meta = json.loads((INPUTS / "gguf_metadata.json").read_text(encoding="utf-8"))
    params = json.loads((INPUTS / "params.json").read_text(encoding="utf-8"))
    hw = json.loads(HW_PATH.read_text(encoding="utf-8"))
    return rows, meta, params, hw


# =============================================================================
# 1. Hardware constants [measured] from sealed hw spec, RIG_POLICY.md, G1/G2/G3
# =============================================================================
def hw_constants(hw):
    return {
        "tp": hw["topology"]["tp"],                                       # [measured] 3
        "bw_hbm_min_gbs": hw["min_gpu_hbm_bw_gbs"],                       # [measured] 839.709 GB/s (min card warm 1140 MHz)
        "bw_hbm_agg_gbs": hw["aggregate_hbm_bw_gbs"],                     # [measured] 2522.358 GB/s
        "vram_ceil_bytes": hw["isa_constants"]["vram_ceiling_bytes_per_gpu"],  # [measured] 32,427,003,904 B (30.2 GiB)
        "peak_dp4a_tmac_s": hw["compute_peaks_per_gpu"]["dp4a_int8_tops"] / 2.0,  # [derived from measured clocks/CUs] 26.8 TMAC/s
        "peak_fp16_tflops": hw["compute_peaks_per_gpu"]["fp16_tflops"],   # [derived] 26.8 TFLOPS
        "peak_fp32_tflops": hw["compute_peaks_per_gpu"]["fp32_tflops"],   # [derived] 13.4 TFLOPS
        "aql_launch_us": hw["launch_overhead"]["aql_launch_us"],          # [measured] 4.5 us
        "empty_wg_ns": hw["launch_overhead"]["empty_wg_launch_ns"],       # [measured] 3.5 ns
        "bar0_sync_floor_us": hw["pcie_bar0"]["sync_overhead_us_per_allreduce"],  # [measured] 12.0 us
        "bar0_g3_ll_m1_us": 12.80,                                        # [measured] G3 live silicon M=1 LL-BAR0
        "bar0_g3_ll_m12_us": 111.04,                                      # [measured] G3 live silicon M=12 LL-BAR0
        "bar0_w33_m1_us": 15.90,                                          # [measured] W33 baseline BAR0 M=1
        "g2_epoch_p50_us": 1.44,                                          # [measured] G2 live silicon 360-WG L2 epoch
        "eta_pure_stream": 0.972226,                                      # [measured] rung1_q2_streamer pure HBM2 stream
        "eta_q2_stream": 0.965377,                                        # [measured] rung1_q2_streamer Q2 dwordx4
        "eta_fp8_g1": 0.781833,                                           # [measured] G1 live silicon FP8 3072B tile
        "eta_t3_g1": 0.491581,                                            # [measured] G1 live silicon T3 3072B tile
        "pcie_p2p_x8_gbs": 6.85,                                          # [measured] RIG_POLICY.md A<->B / B<->C (<pci-45> x8)
        "pcie_p2p_x16_gbs": 12.98,                                        # [measured] RIG_POLICY.md A<->C (0c<->48 x16)
        "l1i_bytes": hw["isa_constants"]["l1i_bytes_per_cu"],             # [measured] 16384 B
        "l1i_overflow_us_per_mult": 31.5,                                 # [measured] v5 live silicon L1I cliff
    }


# =============================================================================
# 2. Exact tensor-table parsing and per-component accounting [derived]
# =============================================================================
def parse_model(rows, params):
    by_blk = collections.defaultdict(list)
    for r in rows:
        name = r["name"]
        bidx = int(name.split(".")[1]) if name.startswith("blk.") else -1
        suf = name.split(".", 2)[2] if bidx >= 0 else name
        tid = int(r["ggml_type_id"])
        dims = [int(x) for x in r["dims"].split("x")]
        nbytes = int(r["bytes"])
        by_blk[bidx].append((name, suf, tid, dims, nbytes))

    gdp_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "ssm_a.weight" for x in ts))
    sattn_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "indexer.attn_k.weight" for x in ts))
    moe_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "ffn_up_exps.weight" for x in ts))
    dense_ffn_blks = sorted(b for b, ts in by_blk.items() if 0 <= b < 40 and any(x[1] == "ffn_up.weight" for x in ts))
    gdp_set, sattn_set = set(gdp_blks), set(sattn_blks)

    def component_and_shard(bidx, suf, tid, layout="even", shard_latent_up=False):
        """Return (component_name, is_mtp, crit_rank_frac, rank_fracs_tuple, sharded_bool)."""
        is_mtp = (bidx == 40)
        if bidx == -1:
            if suf == "token_embd.weight":
                return "embed", False, 1.0, (1.0, 1.0, 1.0), False
            if suf == "output.weight":
                rf = (87392/262144, 87392/262144, 87360/262144) if layout == "even" else (3/8, 2/8, 3/8)
                return "lm_head", False, max(rf), rf, True
            return "norms_hc", False, 1.0, (1.0, 1.0, 1.0), False

        if suf in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
            rf = (1376/4096, 1376/4096, 1344/4096) if layout == "even" else (3/8, 2/8, 3/8)
            return "routed_experts", is_mtp, max(rf), rf, True
        if suf in ("ffn_up_shexp.weight", "ffn_down_shexp.weight"):
            rf = (1376/4096, 1376/4096, 1344/4096) if layout == "even" else (3/8, 2/8, 3/8)
            return "shared_experts", is_mtp, max(rf), rf, True
        if suf in ("ffn_up.weight", "ffn_down.weight"):
            rf = (1/3, 1/3, 1/3) if layout == "even" else (3/8, 2/8, 3/8)
            return "dense_ffn", is_mtp, max(rf), rf, True
        if suf == "ffn_gate_inp.weight":
            return "router_gate", is_mtp, 1.0, (1.0, 1.0, 1.0), False
        if suf == "exp_probs_b.bias":
            return "norms_hc", is_mtp, 1.0, (1.0, 1.0, 1.0), False
        if suf == "ffn_latent_down.weight":
            return "latent_down", is_mtp, 1.0, (1.0, 1.0, 1.0), False
        if suf == "ffn_latent_up.weight":
            if shard_latent_up:
                rf = (1/3, 1/3, 1/3) if layout == "even" else (3/8, 2/8, 3/8)
                return "latent_up", is_mtp, max(rf), rf, True
            return "latent_up", is_mtp, 1.0, (1.0, 1.0, 1.0), False
        if suf.startswith("nextn."):
            return ("mtp_eh_proj" if "eh_proj" in suf else "norms_hc"), True, 1.0, (1.0, 1.0, 1.0), False
        if suf.startswith("indexer."):
            return ("indexer" if tid == 8 or suf == "indexer.proj.weight" else "norms_hc"), is_mtp, 1.0, (1.0, 1.0, 1.0), False
        if suf.startswith("hc_") or "norm" in suf:
            if bidx in gdp_set and suf == "ssm_norm.weight":
                rf = (1/3, 1/3, 1/3) if layout == "even" else (3/8, 2/8, 3/8)
                return "gdp_mixers", False, max(rf), rf, True
            return "norms_hc", is_mtp, 1.0, (1.0, 1.0, 1.0), False
        if bidx in gdp_set:
            rf = (1/3, 1/3, 1/3) if layout == "even" else (3/8, 2/8, 3/8)
            return "gdp_mixers", False, max(rf), rf, True
        # Sparse attention (blk in sattn_set or blk 40)
        if suf in ("attn_q.weight", "attn_output.weight"):
            rf = (6/16, 5/16, 5/16) if layout == "even" else (6/16, 4/16, 6/16)
            return "sattn_qo", is_mtp, max(rf), rf, True
        if suf in ("attn_k.weight", "attn_v.weight"):
            return "sattn_kv", is_mtp, 1.0, (1.0, 1.0, 1.0), False
        raise ValueError(f"Unclassified: {bidx} {suf}")

    def summarize(layout="even", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0"):
        comp = collections.defaultdict(lambda: {
            "tensors": 0, "stored_bytes": 0, "active_bytes_full": 0.0, "active_bytes_crit": 0.0,
            "params_stored": 0, "active_macs_full": 0.0, "active_macs_crit": 0.0,
            "dtypes": set(), "sharded": False,
        })
        mtp = collections.defaultdict(lambda: {
            "tensors": 0, "stored_bytes": 0, "active_bytes_full": 0.0, "active_bytes_crit": 0.0,
            "params_stored": 0, "active_macs_full": 0.0, "active_macs_crit": 0.0,
            "dtypes": set(), "sharded": False,
        })
        rank_vram = [0.0, 0.0, 0.0]

        for bidx, ts in by_blk.items():
            for name, suf, tid, dims, nbytes in ts:
                cname, is_mtp, cfrac, rfracs, sh = component_and_shard(bidx, suf, tid, layout, shard_latent_up)
                el = math.prod(dims)
                eff_bytes = nbytes
                dtype_lbl = TYPE_NAME[tid]
                if cname == "router_gate" and router_fmt == "BF16":
                    eff_bytes = el * 2
                    dtype_lbl = "BF16(opt)"
                elif cname == "router_gate" and router_fmt == "Q8_0":
                    eff_bytes = (el // 32) * 34
                    dtype_lbl = "Q8_0(opt)"
                if cname == "routed_experts" and expert_scale_fmt == "FP16":
                    eff_bytes = (el // 32) * 18
                    dtype_lbl = "E2M1_FP16"

                for rk in range(3):
                    rank_vram[rk] += eff_bytes * rfracs[rk]

                bucket = mtp[cname] if is_mtp else comp[cname]
                bucket["tensors"] += 1
                bucket["stored_bytes"] += eff_bytes
                bucket["params_stored"] += el
                bucket["dtypes"].add(dtype_lbl)
                bucket["sharded"] = sh

                if cname == "embed":
                    act_b = (3072 // 32) * 34
                    act_m = 0.0
                elif cname == "routed_experts":
                    act_b = eff_bytes * (10.0 / 512.0)
                    act_m = el * (10.0 / 512.0)
                elif cname == "norms_hc":
                    act_b = eff_bytes
                    act_m = 0.0
                else:
                    act_b = eff_bytes
                    act_m = float(el) if len(dims) == 2 and suf != "ssm_conv1d.weight" else 0.0

                bucket["active_bytes_full"] += act_b
                bucket["active_bytes_crit"] += act_b * cfrac
                bucket["active_macs_full"] += act_m
                bucket["active_macs_crit"] += act_m * cfrac

        return {
            "trunk": dict(comp),
            "mtp": dict(mtp),
            "rank_vram_weights": rank_vram,
            "counts": {
                "gdp_blks": len(gdp_blks),
                "sattn_blks": len(sattn_blks),
                "moe_blks": len(moe_blks),
                "dense_ffn_blks": len(dense_ffn_blks),
                "mixer_only_blks": 40 - len(moe_blks) - len(dense_ffn_blks),
            },
        }

    return summarize


# =============================================================================
# 3. Dynamic state, KV, collectives, and 3-tier models [derived / assumed]
# =============================================================================
def dynamic_state_bytes(layout="even", ctx_len=2048, m_tokens=1, is_prefill=False):
    gdp_frac = 1/3 if layout == "even" else 3/8
    gdp_state_one = 32 * 24 * 128 * 64 * 4       # 25,165,824 B total
    conv_state_one = 32 * 16896 * 3 * 4          #  6,488,064 B total
    if m_tokens == 1:
        gdp_rw_full = 2 * gdp_state_one
        conv_rw_full = 2 * conv_state_one
    elif not is_prefill:
        # Verify(M): 1 initial read + M snapshot writes (rollback contract)
        gdp_rw_full = (1 + m_tokens) * gdp_state_one
        conv_rw_full = (1 + m_tokens) * conv_state_one
    else:
        gdp_rw_full = 2 * gdp_state_one
        conv_rw_full = 2 * conv_state_one

    eff_kv_rows = min(ctx_len, 2048)
    kv_read_per_tok = 8 * eff_kv_rows * 2 * 256 * 1
    idx_scan_per_tok = (8 * ctx_len * 128 * 1) if ctx_len > 2048 else 0
    if is_prefill:
        kv_bytes_crit = kv_read_per_tok + m_tokens * (8 * 2 * 256 * 1)
        idx_bytes_crit = idx_scan_per_tok + m_tokens * (8 * 128 * 1)
    else:
        kv_bytes_crit = m_tokens * kv_read_per_tok
        idx_bytes_crit = m_tokens * idx_scan_per_tok

    return {
        "gdp_rec_crit": gdp_rw_full * gdp_frac,
        "gdp_conv_crit": conv_rw_full * gdp_frac,
        "kv_sparse_crit": kv_bytes_crit,
        "idx_scan_crit": idx_bytes_crit,
        "total_crit": (gdp_rw_full + conv_rw_full) * gdp_frac + kv_bytes_crit + idx_bytes_crit,
        "gdp_rec_full": gdp_rw_full,
        "gdp_conv_full": conv_rw_full,
    }


def vram_budget(rank_vram_weights, ctx_len, hw_c, m_arena=128):
    trunk_kv = 8 * ctx_len * 2 * 256 * 1.0625
    trunk_idx = 8 * ctx_len * 128 * 1.0625
    mtp_kv = 1 * ctx_len * 2 * 256 * 2.0        # BF16 (fp8_kv_cache: false)
    mtp_idx = 1 * ctx_len * 128 * 1.0625
    gdp_state = (32 * 24 * 128 * 64 * 4 + 32 * 16896 * 3 * 4) / 3.0
    gdp_snaps = 4 * gdp_state
    arena = 256 * 1024**2 if m_arena <= 128 else 512 * 1024**2
    reserve = 128 * 1024**2
    fixed_non_weight = trunk_kv + trunk_idx + mtp_kv + mtp_idx + gdp_state + gdp_snaps + arena + reserve
    worst_weight = max(rank_vram_weights)
    total = worst_weight + fixed_non_weight
    return {
        "ctx_len": ctx_len,
        "worst_weight_gib": worst_weight / 2**30,
        "kv_and_idx_gib": (trunk_kv + trunk_idx + mtp_kv + mtp_idx) / 2**30,
        "gdp_state_and_snaps_gib": (gdp_state + gdp_snaps) / 2**30,
        "arena_and_reserve_gib": (arena + reserve) / 2**30,
        "total_gib": total / 2**30,
        "ceiling_gib": hw_c["vram_ceil_bytes"] / 2**30,
        "headroom_gib": (hw_c["vram_ceil_bytes"] - total) / 2**30,
    }


def uniq_experts(M, ne=512, topk=10):
    return ne * (1.0 - (1.0 - topk / ne) ** M)


def raw_decode_tiers(summarize, hw_c, ctx_len=2048):
    bw = hw_c["bw_hbm_min_gbs"] * 1e9
    s_even = summarize(layout="even", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_even_opt = summarize(layout="even", shard_latent_up=True, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_even_bf16r = summarize(layout="even", shard_latent_up=True, router_fmt="BF16", expert_scale_fmt="UE8M0")
    s_323 = summarize(layout="3:2:3", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_323_fp16s = summarize(layout="3:2:3", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="FP16")

    def crit_bytes(s, layout):
        w = sum(v["active_bytes_crit"] for v in s["trunk"].values())
        st = dynamic_state_bytes(layout=layout, ctx_len=ctx_len, m_tokens=1, is_prefill=False)["total_crit"]
        return w, st, w + st

    colls_opt = 73     # 40 mixers (28 carry latent[768]) + 4 dense FFN + 28 shared experts + 1 head argmax
    colls_first = 101  # +28 separate routed-MoE collectives before fusion onto mixer AR

    launch_opt = (41 * hw_c["aql_launch_us"] + 160 * hw_c["g2_epoch_p50_us"]) / 1e3
    glue_opt = (32 * 7.0 + 8 * 12.0 + 28 * 4.0) / 1e3  # 0.432 ms

    tiers = []
    # Tier 1a: Pure HBM2 silicon floor
    _, _, tot = crit_bytes(s_even, "even")
    t_ms = tot / bw * 1e3
    tiers.append(dict(tier="T1a_pure_hbm_floor", crit_bytes_gb=tot/1e9, eta=1.0,
                      hbm_ms=t_ms, coll_ms=0.0, launch_ms=0.0, glue_ms=0.0,
                      total_ms=t_ms, tok_s=1e3/t_ms, colls=0, launches=0))

    # Tier 1b: Interconnect-constrained hard physics floor (eta=0.972, 73 BAR0 @ 12.0 us, verbatim F32 router)
    _, _, tot = crit_bytes(s_even_opt, "even")
    hbm = tot / (bw * hw_c["eta_pure_stream"]) * 1e3
    coll = colls_opt * hw_c["bar0_sync_floor_us"] / 1e3
    tiers.append(dict(tier="T1b_physics_with_bar0", crit_bytes_gb=tot/1e9, eta=hw_c["eta_pure_stream"],
                      hbm_ms=hbm, coll_ms=coll, launch_ms=0.0, glue_ms=0.0,
                      total_ms=hbm+coll, tok_s=1e3/(hbm+coll), colls=colls_opt, launches=0))

    # Tier 1c: Interconnect-constrained hard physics floor + BF16 router
    _, _, tot = crit_bytes(s_even_bf16r, "even")
    hbm = tot / (bw * hw_c["eta_pure_stream"]) * 1e3
    tiers.append(dict(tier="T1c_physics_with_bar0_bf16r", crit_bytes_gb=tot/1e9, eta=hw_c["eta_pure_stream"],
                      hbm_ms=hbm, coll_ms=coll, launch_ms=0.0, glue_ms=0.0,
                      total_ms=hbm+coll, tok_s=1e3/(hbm+coll), colls=colls_opt, launches=0))

    # Tier 2a: Well-optimized (G1 measured eta=0.782, verbatim F32 router, even TP=3, Layer Engine v3)
    _, _, tot = crit_bytes(s_even_opt, "even")
    hbm = tot / (bw * hw_c["eta_fp8_g1"]) * 1e3
    coll = colls_opt * hw_c["bar0_g3_ll_m1_us"] / 1e3
    t_ms = hbm + coll + launch_opt + glue_opt
    tiers.append(dict(tier="T2a_well_opt_g1_f32r", crit_bytes_gb=tot/1e9, eta=hw_c["eta_fp8_g1"],
                      hbm_ms=hbm, coll_ms=coll, launch_ms=launch_opt, glue_ms=glue_opt,
                      total_ms=t_ms, tok_s=1e3/t_ms, colls=colls_opt, launches=41))

    # Tier 2b: Well-optimized target (dwordx4 eta=0.85, BF16 router, even TP=3, Layer Engine v3)
    _, _, tot = crit_bytes(s_even_bf16r, "even")
    hbm = tot / (bw * 0.85) * 1e3
    t_ms = hbm + coll + launch_opt + glue_opt
    tiers.append(dict(tier="T2b_well_opt_dx4_bf16r", crit_bytes_gb=tot/1e9, eta=0.85,
                      hbm_ms=hbm, coll_ms=coll, launch_ms=launch_opt, glue_ms=glue_opt,
                      total_ms=t_ms, tok_s=1e3/t_ms, colls=colls_opt, launches=41))

    # Tier 2c: Well-optimized if stuck on packer's 3:2:3 layout (eta=0.782, verbatim F32 router)
    _, _, tot = crit_bytes(s_323, "3:2:3")
    hbm = tot / (bw * hw_c["eta_fp8_g1"]) * 1e3
    t_ms = hbm + coll + launch_opt + glue_opt
    tiers.append(dict(tier="T2c_well_opt_323", crit_bytes_gb=tot/1e9, eta=hw_c["eta_fp8_g1"],
                      hbm_ms=hbm, coll_ms=coll, launch_ms=launch_opt, glue_ms=glue_opt,
                      total_ms=t_ms, tok_s=1e3/t_ms, colls=colls_opt, launches=41))

    # Tier 3a: Likely first working version (3:2:3, VJ_E2M1_G32 FP16 scale, eta=0.60, 340 launches, 101 colls @ 15.9 us)
    _, _, tot = crit_bytes(s_323_fp16s, "3:2:3")
    hbm = tot / (bw * 0.60) * 1e3
    coll3 = colls_first * hw_c["bar0_w33_m1_us"] / 1e3
    launch3 = 340 * hw_c["aql_launch_us"] / 1e3
    glue3 = 1.20
    t_ms = hbm + coll3 + launch3 + glue3
    tiers.append(dict(tier="T3a_first_working_mid", crit_bytes_gb=tot/1e9, eta=0.60,
                      hbm_ms=hbm, coll_ms=coll3, launch_ms=launch3, glue_ms=glue3,
                      total_ms=t_ms, tok_s=1e3/t_ms, colls=colls_first, launches=340))

    # Tier 3b: First working version conservative (eta=0.50, 450 launches, host sync)
    hbm = tot / (bw * 0.50) * 1e3
    launch3b = 450 * hw_c["aql_launch_us"] / 1e3
    glue3b = 1.80
    t_ms = hbm + coll3 + launch3b + glue3b
    tiers.append(dict(tier="T3b_first_working_low", crit_bytes_gb=tot/1e9, eta=0.50,
                      hbm_ms=hbm, coll_ms=coll3, launch_ms=launch3b, glue_ms=glue3b,
                      total_ms=t_ms, tok_s=1e3/t_ms, colls=colls_first, launches=450))
    return tiers


def raw_lever_waterfall(summarize, hw_c, ctx_len=2048):
    """Step-by-step Raw M=1 waterfall from First Working (T3a) -> Well-Optimized Target (T2b)."""
    bw = hw_c["bw_hbm_min_gbs"] * 1e9

    def eval_cfg(label, layout, shard_lu, router_fmt, exp_fmt, eta, colls, coll_us, launches, g2_bars, glue_ms):
        s = summarize(layout=layout, shard_latent_up=shard_lu, router_fmt=router_fmt, expert_scale_fmt=exp_fmt)
        w = sum(v["active_bytes_crit"] for v in s["trunk"].values())
        st = dynamic_state_bytes(layout=layout, ctx_len=ctx_len, m_tokens=1, is_prefill=False)["total_crit"]
        tot_b = w + st
        hbm = tot_b / (bw * eta) * 1e3
        coll = colls * coll_us / 1e3
        disp = (launches * hw_c["aql_launch_us"] + g2_bars * hw_c["g2_epoch_p50_us"]) / 1e3
        t_ms = hbm + coll + disp + glue_ms
        return dict(label=label, crit_gb=tot_b/1e9, hbm_ms=hbm, coll_ms=coll, disp_ms=disp, glue_ms=glue_ms,
                    total_ms=t_ms, tok_s=1e3/t_ms)

    steps = [
        eval_cfg("0. First working baseline (3:2:3, FP16-scale MXFP4, eta=0.60, 340L, 101C)",
                 "3:2:3", False, "F32", "FP16", 0.60, 101, 15.90, 340, 0, 1.20),
        eval_cfg("1. Persistent Layer Engine + fused glue (340L->41L + 160 G2, glue 1.20->0.43ms)",
                 "3:2:3", False, "F32", "FP16", 0.60, 101, 15.90, 41, 160, 0.432),
        eval_cfg("2. Weight-streaming Q8/MXFP4 kernels (eta 0.60 -> 0.782 G1 measured)",
                 "3:2:3", False, "F32", "FP16", hw_c["eta_fp8_g1"], 101, 15.90, 41, 160, 0.432),
        eval_cfg("3. Fuse routed latent[768] onto mixer AR + G3 LL-BAR0 (101C@15.9 -> 73C@12.8)",
                 "3:2:3", False, "F32", "FP16", hw_c["eta_fp8_g1"], 73, 12.80, 41, 160, 0.432),
        eval_cfg("4. Switch 3:2:3 -> even 32-aligned TP=3 + native UE8M0 MXFP4 + shard latent_up",
                 "even", True, "F32", "UE8M0", hw_c["eta_fp8_g1"], 73, 12.80, 41, 160, 0.432),
        eval_cfg("5. dwordx4 Q8/MXFP4 streaming (eta 0.782 -> 0.850) + BF16 router",
                 "even", True, "BF16", "UE8M0", 0.85, 73, 12.80, 41, 160, 0.432),
    ]
    for i in range(len(steps)):
        steps[i]["delta_ms"] = 0.0 if i == 0 else steps[i]["total_ms"] - steps[i-1]["total_ms"]
        steps[i]["delta_tok_s"] = 0.0 if i == 0 else steps[i]["tok_s"] - steps[i-1]["tok_s"]
    return steps


def mtp_decode_tiers(summarize, hw_c, ctx_len=2048):
    bw = hw_c["bw_hbm_min_gbs"] * 1e9
    s_even_opt = summarize(layout="even", shard_latent_up=True, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_even_bf16r = summarize(layout="even", shard_latent_up=True, router_fmt="BF16", expert_scale_fmt="UE8M0")
    s_323_fp16s = summarize(layout="3:2:3", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="FP16")

    def eval_mtp(s, layout, K, p_step, eta, head_frac, coll_us_m1, launch_ms_verify, launch_ms_draft_step,
                 glue_ms_verify_m1, glue_ms_draft_step, colls_verify, colls_draft_step):
        M = K + 1
        e_acc = 1.0 + sum(p_step ** i for i in range(1, K + 1))

        mtp_w_crit = sum(v["active_bytes_crit"] for v in s["mtp"].values())
        mtp_kv_crit = min(ctx_len, 2048) * 2 * 256 * 2.0  # BF16 KV (fp8_kv_cache: false)
        mtp_idx_crit = (ctx_len * 128 * 1.0) if ctx_len > 2048 else 0.0
        head_crit = s["trunk"]["lm_head"]["active_bytes_crit"] * head_frac
        draft_bytes_per_step = mtp_w_crit + mtp_kv_crit + mtp_idx_crit + head_crit
        draft_hbm_ms = K * (draft_bytes_per_step / (bw * eta) * 1e3)
        draft_coll_ms = K * (colls_draft_step * coll_us_m1 / 1e3)
        draft_ms = draft_hbm_ms + draft_coll_ms + K * (launch_ms_draft_step + glue_ms_draft_step)

        dense_trunk_crit = sum(v["active_bytes_crit"] for k, v in s["trunk"].items() if k != "routed_experts")
        routed_m1_crit = s["trunk"]["routed_experts"]["active_bytes_crit"]
        u_m = uniq_experts(M)
        routed_m_crit = routed_m1_crit * (u_m / 10.0)
        dyn_m = dynamic_state_bytes(layout=layout, ctx_len=ctx_len, m_tokens=M, is_prefill=False)["total_crit"]
        verify_bytes_crit = dense_trunk_crit + routed_m_crit + dyn_m
        verify_hbm_ms = verify_bytes_crit / (bw * eta) * 1e3

        extra_wire_us = (M - 1) * (3072 * 2 * 1.0) / (hw_c["pcie_p2p_x8_gbs"] * 1e3)
        coll_us_m = coll_us_m1 + extra_wire_us
        verify_coll_ms = colls_verify * coll_us_m / 1e3
        verify_glue_ms = glue_ms_verify_m1 * (1.0 + 0.35 * (M - 1))
        verify_ms = verify_hbm_ms + verify_coll_ms + launch_ms_verify + verify_glue_ms

        step_ms = draft_ms + verify_ms
        return dict(K=K, M=M, p=p_step, e_accept=e_acc, head_frac=head_frac, unique_exp=u_m,
                    draft_bytes_mb=draft_bytes_per_step/1e6, verify_bytes_gb=verify_bytes_crit/1e9,
                    draft_ms=draft_ms, verify_ms=verify_ms, step_ms=step_ms, tok_s=e_acc*1e3/step_ms)

    results = []
    for K in (1, 2, 3):
        r = eval_mtp(s_even_opt, "even", K, 0.70, hw_c["eta_pure_stream"], 0.125,
                     hw_c["bar0_sync_floor_us"], 0.0, 0.0, 0.0, 0.0, 73, 3)
        r["tier"] = f"T1_physics_K{K}"
        results.append(r)

    launch_v = (41 * hw_c["aql_launch_us"] + 160 * hw_c["g2_epoch_p50_us"]) / 1e3
    launch_d = (2 * hw_c["aql_launch_us"] + 4 * hw_c["g2_epoch_p50_us"]) / 1e3
    glue_v = (32 * 7.0 + 8 * 12.0 + 28 * 4.0) / 1e3
    glue_d = 0.025
    for p_step in (0.55, 0.70, 0.85):
        for K in (1, 2, 3):
            for hf in (0.125, 1.0):
                r = eval_mtp(s_even_opt, "even", K, p_step, hw_c["eta_fp8_g1"], hf,
                             hw_c["bar0_g3_ll_m1_us"], launch_v, launch_d, glue_v, glue_d, 73, 3)
                r["tier"] = f"T2a_opt_g1_p{int(p_step*100)}_K{K}_hf{hf}"
                results.append(r)
    for K in (1, 2, 3):
        r = eval_mtp(s_even_bf16r, "even", K, 0.70, 0.85, 0.125,
                     hw_c["bar0_g3_ll_m1_us"], launch_v, launch_d, glue_v, glue_d, 73, 3)
        r["tier"] = f"T2b_opt_dx4_p70_K{K}"
        results.append(r)

    launch_v3 = 340 * hw_c["aql_launch_us"] / 1e3
    launch_d3 = 12 * hw_c["aql_launch_us"] / 1e3
    for K in (1, 2, 3):
        r = eval_mtp(s_323_fp16s, "3:2:3", K, 0.70, 0.60, 1.0,
                     hw_c["bar0_w33_m1_us"], launch_v3, launch_d3, 1.20, 0.08, 101, 4)
        r["tier"] = f"T3_first_working_p70_K{K}_fullhead"
        results.append(r)
        r2 = eval_mtp(s_323_fp16s, "3:2:3", K, 0.70, 0.60, 0.125,
                      hw_c["bar0_w33_m1_us"], launch_v3, launch_d3, 1.20, 0.08, 101, 4)
        r2["tier"] = f"T3_first_working_p70_K{K}_shortlist"
        results.append(r2)
    return results


def prefill_tiers(summarize, hw_c, ctx_len=2048):
    """Component-wise roofline & rig-calibrated tiers for Prefill (M=64, 128, 256, 512)."""
    bw = hw_c["bw_hbm_min_gbs"] * 1e9
    peak_dp4a = hw_c["peak_dp4a_tmac_s"] * 1e12
    peak_fp32 = hw_c["peak_fp32_tflops"] * 1e12
    pcie_x8 = hw_c["pcie_p2p_x8_gbs"] * 1e9

    s_even = summarize(layout="even", shard_latent_up=True, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_323 = summarize(layout="3:2:3", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="FP16")

    def eval_prefill(s, layout, M, eta_hbm, dp4a_eff_dense, eta_moe_grouped, fp32_eff,
                     coll_topo_mult, coll_bytes_per_elem, coll_sync_us, n_launches,
                     aux_ms_per_512, serial_gdp=False):
        dense_w_crit = sum(v["active_bytes_crit"] for k, v in s["trunk"].items()
                           if k not in ("routed_experts", "lm_head", "embed"))
        dense_macs_per_tok = sum(v["active_macs_crit"] for k, v in s["trunk"].items()
                                 if k not in ("routed_experts", "lm_head", "embed"))
        # MTP blk.40 KV append needs eh_proj + attn_k/v + indexer_k (not MTP FFN/MoE for positions < L-1)
        mtp_kv_keys = ("mtp_eh_proj", "sattn_kv", "indexer")
        mtp_kv_w = sum(s["mtp"][k]["active_bytes_crit"] for k in mtp_kv_keys)
        mtp_kv_macs = sum(s["mtp"][k]["active_macs_crit"] for k in mtp_kv_keys)
        head_w = s["trunk"]["lm_head"]["active_bytes_crit"]

        dense_hbm_ms = (dense_w_crit + mtp_kv_w + head_w) / (bw * eta_hbm) * 1e3
        dense_comp_ms = (M * (dense_macs_per_tok + mtp_kv_macs)) / (peak_dp4a * dp4a_eff_dense) * 1e3
        dense_ms = max(dense_hbm_ms, dense_comp_ms)

        u_m = uniq_experts(M)
        routed_m1_crit = s["trunk"]["routed_experts"]["active_bytes_crit"]
        routed_hbm_bytes = routed_m1_crit * (u_m / 10.0)
        routed_macs = M * s["trunk"]["routed_experts"]["active_macs_crit"]
        routed_hbm_ms = routed_hbm_bytes / (bw * eta_moe_grouped) * 1e3
        routed_comp_ms = routed_macs / (peak_dp4a * dp4a_eff_dense) * 1e3
        moe_ms = max(routed_hbm_ms, routed_comp_ms)

        gdp_heads_crit = 8 if layout == "even" else 9
        gdp_flops = M * 32 * gdp_heads_crit * 3 * 5 * 128 * 64
        if serial_gdp:
            gdp_state_rw = M * 32 * gdp_heads_crit * 128 * 64 * 4 * 2
            gdp_ms = max(gdp_state_rw / (bw * eta_hbm) * 1e3, gdp_flops / (peak_fp32 * fp32_eff) * 1e3)
        else:
            gdp_state_rw = 32 * gdp_heads_crit * 128 * 64 * 4 * 2
            gdp_ms = max(gdp_state_rw / (bw * eta_hbm) * 1e3, gdp_flops / (peak_fp32 * fp32_eff) * 1e3)

        eff_attn_len = min(ctx_len, 2048)
        sattn_heads_crit = 6
        sattn_flops = M * 8 * sattn_heads_crit * eff_attn_len * 256 * 4
        idx_flops = (M * 8 * 4 * ctx_len * 128 * 2) if ctx_len > 2048 else 0
        attn_ms = (sattn_flops + idx_flops) / (peak_fp32 * fp32_eff) * 1e3

        # 72 trunk collectives on <pci-45> (6.85 GB/s unidirectional x8 uplink)
        coll_elems_per_tok = 72 * 3072 + 28 * 768
        pcie_wire_bytes_x8 = M * coll_elems_per_tok * coll_bytes_per_elem * coll_topo_mult
        pcie_ms = pcie_wire_bytes_x8 / pcie_x8 * 1e3 + 72 * coll_sync_us / 1e3

        # Activation quant (FP32->Q8_1), RMSNorm, HC 3-stream mix, CSR sort/scatter/combine
        aux_ms = aux_ms_per_512 * (M / 512.0)
        launch_ms = n_launches * hw_c["aql_launch_us"] / 1e3

        total_ms = dense_ms + moe_ms + gdp_ms + attn_ms + pcie_ms + aux_ms + launch_ms
        return dict(M=M, unique_exp=u_m, tok_per_exp=M*10.0/512.0,
                    dense_ms=dense_ms, dense_bound="COMP" if dense_comp_ms >= dense_hbm_ms else "HBM",
                    moe_ms=moe_ms, moe_bound="COMP" if routed_comp_ms >= routed_hbm_ms else "HBM",
                    gdp_ms=gdp_ms, attn_ms=attn_ms, pcie_ms=pcie_ms, aux_ms=aux_ms, launch_ms=launch_ms,
                    pcie_wire_mb=pcie_wire_bytes_x8/1e6, total_ms=total_ms, tok_s=M*1e3/total_ms)

    out = []
    for M in (64, 128, 256, 512):
        # Tier 1a: Hard physics bound (100% HBM/DP4A/FP32, star-1x INT8 BAR0 @ 6.85 GB/s, 0 aux/launch)
        r = eval_prefill(s_even, "even", M, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, hw_c["bar0_sync_floor_us"], 0, 0.0)
        r["tier"] = f"T1a_physics_i8star_M{M}"
        out.append(r)
        # Tier 1b: Hard physics bound with FP16 star-1x BAR0
        r = eval_prefill(s_even, "even", M, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, hw_c["bar0_sync_floor_us"], 0, 0.0)
        r["tier"] = f"T1b_physics_fp16star_M{M}"
        out.append(r)
        # Tier 2a: Well-optimized target (28% DP4A tiled Q8, eta=0.60 grouped MXFP4, 25% FP32 WY/FA, INT8 star BAR0)
        r = eval_prefill(s_even, "even", M, 0.78, 0.28, 0.60, 0.25, 1.0, 1.0, hw_c["bar0_g3_ll_m1_us"], 300, 15.0)
        r["tier"] = f"T2a_opt_i8star_M{M}"
        out.append(r)
        # Tier 2b: Well-optimized conservative (22% DP4A, eta=0.50 grouped MoE, 20% FP32, FP16 ring 4/3x BAR0)
        r = eval_prefill(s_even, "even", M, 0.75, 0.22, 0.50, 0.20, 4/3, 2.0, hw_c["bar0_g3_ll_m1_us"], 340, 22.0)
        r["tier"] = f"T2b_opt_fp16ring_M{M}"
        out.append(r)
        # Tier 3a: First working batched version (3:2:3, 15% DP4A, eta=0.30 naive grouped MoE, FP16 a2a 2.0x BAR0)
        r = eval_prefill(s_323, "3:2:3", M, 0.60, 0.15, 0.30, 0.15, 2.0, 2.0, hw_c["bar0_w33_m1_us"], 450, 45.0, serial_gdp=False)
        r["tier"] = f"T3a_first_batched_M{M}"
        out.append(r)
    # Tier 3b: First working verify-path fallback (M=8 chunk, serial GDP, no grouped MoE — like DS41 initial 181-218 t/s)
    r_fb = eval_prefill(s_323, "3:2:3", 8, 0.55, 0.12, 0.45, 0.15, 2.0, 2.0, hw_c["bar0_w33_m1_us"], 340, 1.5, serial_gdp=True)
    r_fb["tier"] = "T3b_first_verify_fallback_M8"
    out.append(r_fb)
    return out


def audit_ceiling_py(summarize):
    """Exact MB-by-MB audit comparing inputs/ceiling.py (1.82 GB even / 2.04 GB 3:2:3) vs real GGUF."""
    s_even = summarize(layout="even", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_323 = summarize(layout="3:2:3", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0")
    dyn_e = dynamic_state_bytes("even", 2048, 1, False)

    # ceiling.py computed: (trunk * 1.0625 + head * 1.0625 + act_exp * 0.53125 + gdp_rec + kv_sparse) / 3
    # Let's compute exact deltas on the even split:
    deltas = [
        ("Router gate F32 (176.2 MB) replicated vs Q8/3 (15.6 MB)",
         s_even["trunk"]["router_gate"]["active_bytes_crit"] - (44040192 * 1.0625 / 3)),
        ("Latent down+up (140.4 MB) replicated vs /3 (46.8 MB)",
         (s_even["trunk"]["latent_down"]["active_bytes_crit"] + s_even["trunk"]["latent_up"]["active_bytes_crit"]) * (2/3)),
        ("Sparse attn wk/wv + indexer (30.5 MB) replicated vs /3 (10.2 MB)",
         (s_even["trunk"]["sattn_kv"]["active_bytes_crit"] + s_even["trunk"]["indexer"]["active_bytes_crit"]) * (2/3)),
        ("Sparse attn wq/wo 16 heads -> 6/16 (37.5%) vs 1/3 (33.3%)",
         s_even["trunk"]["sattn_qo"]["active_bytes_full"] * (6/16 - 1/3)),
        ("Sparse KV top-2048 (8.39 MB, 1 KV head) replicated vs /3 (2.80 MB)",
         dyn_e["kv_sparse_crit"] * (2/3)),
        ("MoE + shared hidden=4096 32-aligned 43/128 (33.59%) vs 1/3",
         (s_even["trunk"]["routed_experts"]["active_bytes_full"] + s_even["trunk"]["shared_experts"]["active_bytes_full"]) * (1376/4096 - 1/3)),
        ("GDP conv1d F32 weight (8.65 MB vs Q8) + conv1d state R+W (4.33 MB/card)",
         (s_even["trunk"]["gdp_mixers"]["active_bytes_crit"] - (1.9746e9 * 1.0625 / 3)) + dyn_e["gdp_conv_crit"]),
        ("Norms + HC + router biases F32 (1.60 MB) replicated",
         s_even["trunk"]["norms_hc"]["active_bytes_crit"]),
    ]
    real_even_gb = (sum(v["active_bytes_crit"] for v in s_even["trunk"].values()) + dyn_e["total_crit"]) / 1e9
    real_323_gb = (sum(v["active_bytes_crit"] for v in s_323["trunk"].values()) + dynamic_state_bytes("3:2:3", 2048, 1, False)["total_crit"]) / 1e9
    return dict(ceiling_even_gb=1.820, real_even_gb=real_even_gb,
                ceiling_323_gb=2.040, real_323_gb=real_323_gb,
                deltas_mb=[(lbl, d/1e6) for lbl, d in deltas],
                sum_deltas_mb=sum(d for _, d in deltas)/1e6)


def main():
    rows, meta, params, hw = load_data()
    hw_c = hw_constants(hw)
    summarize = parse_model(rows, params)

    s_even = summarize(layout="even", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0")
    s_323 = summarize(layout="3:2:3", shard_latent_up=False, router_fmt="F32", expert_scale_fmt="UE8M0")

    print("=" * 98)
    print("MISTRAL 5 NANO (NEMOCHONK-NANO 95B A7B) — REPRODUCIBLE SPEED FORECAST (3x MI50 gfx906)")
    print("=" * 98)
    tot_stored = sum(v["stored_bytes"] for v in s_even["trunk"].values()) + sum(v["stored_bytes"] for v in s_even["mtp"].values())
    tot_params = sum(v["params_stored"] for v in s_even["trunk"].values()) + sum(v["params_stored"] for v in s_even["mtp"].values())
    print(f"GGUF inventory [derived]: {len(rows)} tensors, {tot_params/1e9:.4f}B params, {tot_stored/1e9:.4f} GB ({tot_stored/2**30:.3f} GiB)")
    print(f"Block layout [derived]: 40 trunk blocks ({s_even['counts']}) + 1 MTP block (blk.40)")

    print("\n--- 1. PER-COMPONENT M=1 ACTIVE BYTES & COMPUTE (TRUNK + HEAD, EVEN 32-ALIGNED vs 3:2:3) ---")
    print(f"{'Component':16s} {'Dtypes':10s} {'Stored MB':>10s} {'ActFull MB':>10s} {'EvenCrit MB':>11s} {'323Crit MB':>10s} {'Full GMAC':>9s} {'Even GMAC':>9s}")
    order = ["gdp_mixers", "routed_experts", "lm_head", "shared_experts", "router_gate",
             "dense_ffn", "sattn_qo", "latent_down", "latent_up", "indexer", "sattn_kv", "norms_hc", "embed"]
    sum_st = sum_af = sum_ec = sum_3c = sum_mf = sum_mc = 0.0
    for k in order:
        ve, v3 = s_even["trunk"][k], s_323["trunk"][k]
        sum_st += ve["stored_bytes"]; sum_af += ve["active_bytes_full"]
        sum_ec += ve["active_bytes_crit"]; sum_3c += v3["active_bytes_crit"]
        sum_mf += ve["active_macs_full"]; sum_mc += ve["active_macs_crit"]
        print(f"{k:16s} {','.join(sorted(ve['dtypes'])):10s} {ve['stored_bytes']/1e6:10.3f} {ve['active_bytes_full']/1e6:10.3f} "
              f"{ve['active_bytes_crit']/1e6:11.3f} {v3['active_bytes_crit']/1e6:10.3f} {ve['active_macs_full']/1e9:9.4f} {ve['active_macs_crit']/1e9:9.4f}")
    dyn_e = dynamic_state_bytes("even", 2048, 1, False)
    dyn_3 = dynamic_state_bytes("3:2:3", 2048, 1, False)
    print(f"{'dyn_state(L=2K)':16s} {'FP32+FP8':10s} {'--':>10s} {(dyn_e['gdp_rec_full']+dyn_e['gdp_conv_full']+dyn_e['kv_sparse_crit'])/1e6:10.3f} "
          f"{dyn_e['total_crit']/1e6:11.3f} {dyn_3['total_crit']/1e6:10.3f} {'--':>9s} {'--':>9s}")
    print("-" * 98)
    print(f"{'TRUNK TOTAL':16s} {'':10s} {sum_st/1e6:10.3f} {(sum_af+dyn_e['gdp_rec_full']+dyn_e['gdp_conv_full']+dyn_e['kv_sparse_crit'])/1e6:10.3f} "
          f"{(sum_ec+dyn_e['total_crit'])/1e6:11.3f} {(sum_3c+dyn_3['total_crit'])/1e6:10.3f} {sum_mf/1e9:9.4f} {sum_mc/1e9:9.4f}")

    print("\n--- 1b. AUDIT OF inputs/ceiling.py vs REAL GGUF TENSOR TABLE ---")
    aud = audit_ceiling_py(summarize)
    print(f"  ceiling.py even={aud['ceiling_even_gb']:.3f} GB vs real GGUF even={aud['real_even_gb']:.3f} GB (delta=+{(aud['real_even_gb']-aud['ceiling_even_gb'])*1000:.1f} MB)")
    print(f"  ceiling.py 3:2:3={aud['ceiling_323_gb']:.3f} GB vs real GGUF 3:2:3={aud['real_323_gb']:.3f} GB (delta=+{(aud['real_323_gb']-aud['ceiling_323_gb'])*1000:.1f} MB)")
    for lbl, dmb in aud["deltas_mb"]:
        print(f"    {dmb:+7.2f} MB : {lbl}")
    print(f"    SUM      : {aud['sum_deltas_mb']:+7.2f} MB")

    print("\n--- 1c. PER-COMPONENT INTER-CARD BAR0 TRAFFIC & LAUNCH COUNTS (M=1 TRUNK + HEAD) ---")
    comp_comm = [
        ("gdp_mixers (12 no-MoE)",        12, 3072*2,  12*4,  12,  12*2),
        ("gdp_mixers (20 +MoE latent)",   20, 3840*2,  20*4,  20,  20*3),
        ("sattn_mixers (8 +MoE latent)",   8, 3840*2,   8*5,   8,   8*5),
        ("dense_ffn (4 blks)",             4, 3072*2,   4*3,   0,   4*2),
        ("routed_experts (28 blks)",       0,      0,  28*3,   0,   0),
        ("shared_experts+lat_up (28)",    28, 3072*2,  28*2,   0,  28*1),
        ("embed+norms+lm_head+argmax",     1,      8,    20,   1,   0),
    ]
    print(f"  {'Component':30s} {'Colls':>5s} {'B/coll':>7s} {'Wire KB':>8s} {'L_T3':>5s} {'L_T2':>5s} {'G2_T2':>5s}")
    tc = tw = lt3 = lt2 = g2t2 = 0
    for lbl, nc, bpc, l3, l2, g2 in comp_comm:
        wk = nc * bpc / 1e3
        tc += nc; tw += nc * bpc; lt3 += l3; lt2 += l2; g2t2 += g2
        print(f"  {lbl:30s} {nc:5d} {bpc:7d} {wk:8.2f} {l3:5d} {l2:5d} {g2:5d}")
    print(f"  {'TOTAL (opt 73 colls)':30s} {tc:5d} {'--':>7s} {tw/1e3:8.2f} {lt3:5d} {lt2:5d} {g2t2:5d}")

    print("\n--- 2. VRAM HEADROOM PER CARD (EVEN TP=3 vs 30.2 GiB SEALED CEILING) ---")
    for ctx in (4096, 32768, 131072, 1048576):
        vb = vram_budget(s_even["rank_vram_weights"], ctx, hw_c, m_arena=512 if ctx <= 131072 else 128)
        print(f"  ctx={ctx:7d}: weights={vb['worst_weight_gib']:.2f} + KV/idx={vb['kv_and_idx_gib']:.2f} + GDP={vb['gdp_state_and_snaps_gib']:.2f} "
              f"+ arena/res={vb['arena_and_reserve_gib']:.2f} = {vb['total_gib']:.2f} / {vb['ceiling_gib']:.2f} GiB (headroom={vb['headroom_gib']:+.2f} GiB)")

    print("\n--- 3. RAW M=1 DECODE (THREE TIERS, L=2048) ---")
    raw = raw_decode_tiers(summarize, hw_c, ctx_len=2048)
    print(f"{'Tier':28s} {'CritGB':>6s} {'eta':>5s} {'HBM':>6s} {'BAR0':>6s} {'Disp':>6s} {'Glue':>6s} {'Total':>7s} {'tok/s':>7s}")
    for r in raw:
        print(f"{r['tier']:28s} {r['crit_bytes_gb']:6.3f} {r['eta']:5.3f} {r['hbm_ms']:6.2f} {r['coll_ms']:6.2f} "
              f"{r['launch_ms']:6.2f} {r['glue_ms']:6.2f} {r['total_ms']:7.2f} {r['tok_s']:7.1f}")

    print("\n--- 3b. RAW M=1 OPTIMIZATION WATERFALL (FIRST WORKING -> WELL-OPTIMIZED TARGET) ---")
    wf = raw_lever_waterfall(summarize, hw_c, ctx_len=2048)
    for st in wf:
        print(f"  {st['total_ms']:5.2f} ms ({st['tok_s']:5.1f} t/s) [d={st['delta_ms']:+5.2f} ms / {st['delta_tok_s']:+5.1f} t/s] | {st['label']}")

    print("\n--- 4. MTP (DEPTH-3, K=1..3) DECODE (ASSUMED ACCEPTANCE p) ---")
    mtp_res = mtp_decode_tiers(summarize, hw_c, ctx_len=2048)
    print(f"{'Tier':36s} {'K':>2s} {'p':>4s} {'E[acc]':>6s} {'UniqE':>5s} {'Draft':>6s} {'Verif':>6s} {'Step':>6s} {'tok/s':>7s}")
    for r in mtp_res:
        if r["tier"].startswith(("T1_", "T2b_", "T3_")) or (r["tier"].startswith("T2a_") and (r["p"] == 0.70 or (r["K"] == 3 and r["head_frac"] == 0.125))):
            print(f"{r['tier']:36s} {r['K']:2d} {r['p']:4.2f} {r['e_accept']:6.2f} {r['unique_exp']:5.1f} "
                  f"{r['draft_ms']:6.2f} {r['verify_ms']:6.2f} {r['step_ms']:6.2f} {r['tok_s']:7.1f}")

    print("\n--- 5. PREFILL (THREE TIERS, COMPONENT-WISE ROOFLINE + PCIe x8 @ 6.85 GB/s, L=2048) ---")
    pf_res = prefill_tiers(summarize, hw_c, ctx_len=2048)
    print(f"{'Tier':30s} {'M':>4s} {'Dense':>6s} {'MoE':>6s} {'GDP':>5s} {'Attn':>5s} {'PCIe':>5s} {'Aux':>5s} {'Disp':>4s} {'Total':>6s} {'tok/s':>6s}")
    for r in pf_res:
        if r["M"] in (8, 512) or r["tier"].startswith(("T1a_", "T2a_", "T3a_")):
            print(f"{r['tier']:30s} {r['M']:4d} {r['dense_ms']:6.1f} {r['moe_ms']:6.1f} {r['gdp_ms']:5.1f} "
                  f"{r['attn_ms']:5.1f} {r['pcie_ms']:5.1f} {r['aux_ms']:5.1f} {r['launch_ms']:4.1f} {r['total_ms']:6.1f} {r['tok_s']:6.0f}")

    print("\n--- 5b. PREFILL LONG-CONTEXT SENSITIVITY (T2a M=512, INT8 star BAR0) ---")
    for ctx in (2048, 32768, 131072):
        pf_ctx = [x for x in prefill_tiers(summarize, hw_c, ctx_len=ctx) if x["tier"] == "T2a_opt_i8star_M512"][0]
        print(f"  L={ctx:6d}: attn+idx={pf_ctx['attn_ms']:5.1f} ms, total={pf_ctx['total_ms']:6.1f} ms -> {pf_ctx['tok_s']:6.0f} tok/s")

    (ROOT / "forecast_results.json").write_text(json.dumps({
        "audit": aud, "raw": raw, "waterfall": wf, "mtp": mtp_res, "prefill": pf_res
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
