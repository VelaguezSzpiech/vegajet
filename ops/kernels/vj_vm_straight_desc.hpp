// SPDX-License-Identifier: AGPL-3.0-only
// Model-agnostic straight-line persistent block descriptors for vj_vm_straight.hip (gfx906).
// Eliminates the while(pc) switch(op) bytecode interpreter and mid-block buffer_wbinvl1 wipes.
#pragma once
#include <cstdint>
#include <type_traits>

namespace vegajet::vm {

// Shared HC pre-mix descriptor (used at attention-site and FFN-site when hc > 1).
struct alignas(16) HcSiteDesc {
    uint64_t norm_w;          // [hc, d] FP32
    uint64_t down_w, down_s;  // [hc_rank + hc, hc*d] Q8 + FP16 scales
    uint64_t up_w, up_s;      // [hc*d, hc_rank] Q8 + FP16 scales
    uint64_t xn;              // scratch [hc, d] FP32
    uint64_t xq, xd;          // scratch [hc*d] Q8 + [hc*d/32] FP32 scales
    uint64_t li;              // scratch [hc_rank + hc] FP32 (inject sits at li + hc_rank)
    uint32_t hc, d, hc_rank, pad;
};
static_assert(std::is_trivially_copyable<HcSiteDesc>::value, "HcSiteDesc POD");

// Straight-line GDN block descriptor:
// [optional PLE] -> hc_attn_pre -> (qkv_gate || beta_alpha) -> GdnConv -> GdnDelta -> GatedNorm+Q8
// -> ssm_out -> [optional ArTile] -> fused(HcPost + hc_ffn_norm_q8) -> hc_ffn_down -> hc_ffn_up_reduce_q8_sub4.
struct alignas(16) GdnStraightDesc {
    uint64_t hc_buf;          // $hc [hc, d] FP32 (in/out)
    uint64_t bar_base;        // 10 contiguous 128-byte barrier slots
    // Optional PLE (has_ple != 0)
    uint64_t pe_in;           // $pe [pe_dim] FP32
    uint64_t pe_q, pe_s;      // scratch Q8
    uint64_t ple_kw, ple_ks;  // ple_key [hc*d, pe_dim] Q8
    uint64_t ple_vw, ple_vs;  // ple_value [d, pe_dim] Q8
    uint64_t ple_pk, ple_pv;  // scratch [hc*d], [d] FP32
    uint64_t ple_nw, ple_pg;  // ple_norm_key [2, hc, d], scratch pg [hc*d]
    uint64_t ple_cnw, ple_pn; // ple_norm_conv [hc, d], scratch pn [hc*d]
    uint64_t ple_cw, ple_hist;// ple_conv1d [hc*d, K], hist [hc*d, (K-1)*dil]
    uint32_t has_ple, pe_dim, ple_k, ple_dil;
    // HC sites
    HcSiteDesc hc_attn;
    HcSiteDesc hc_ffn;
    // Reduced mixer input scratch
    uint64_t acq, acs;        // [d] Q8 + [d/32] FP32
    // GDN projections & state
    uint64_t qkvz_w, qkvz_s;  // attn_qkv_gate [2*nk*dk + 2*nv*dv, d] Q8
    uint64_t ba_w, ba_s;      // ssm_beta_alpha [2*nv, d] Q8
    uint64_t qkvz_out, ba_out;// scratch [qkvz_rows], [2*nv] FP32
    uint64_t conv_w, conv_st, conv_out; // ssm_conv1d [ch, K], state [ch, K-1], out [ch]
    uint64_t dt_bias, a_arr, gdn_st, gdn_out; // GdnDelta
    uint64_t ssm_nw;          // ssm_norm [dv] FP32 (0 = gamma absorbed into out_w; scalar inv folded into Q8_1 scale)
    uint64_t oq, os;          // scratch [nv*dv] Q8 + FP32 scales
    uint64_t out_w, out_s;    // ssm_out [d, nv*dv] Q8
    uint64_t mo;              // scratch [d] FP32
    uint64_t ar_desc;         // optional ArTileDesc* (0 = replicated mixer)
    // Outputs for FFN block
    uint64_t fcur, fcq, fcs;  // [d] FP32, [d] Q8, [d/32] FP32
    uint64_t efq, efs;        // optional Sub4Activation [d/2] int4, [2*d/32] FP32 (0 = unused)
    uint32_t nk, nv, dk, dv;
    uint32_t conv_k, qkvz_rows, ba_rows, ar_idx;
    float eps;
    uint32_t silu_gate;
    uint64_t prof_va;
    uint64_t hc_ss_va;        // optional [hc] FP32 precomputed sum-of-squares from prior MoE (0 = compute in-kernel)
};
static_assert(std::is_trivially_copyable<GdnStraightDesc>::value, "GdnStraightDesc POD");

// Straight-line M-token PLE verify descriptor (dispatched right before GdnStraightDesc when a layer has PLE).
struct alignas(16) PleVerifyDesc {
    uint64_t hc_buf;          // $hc [M, hc, d] FP32 (in/out)
    uint64_t bar_base;        // dedicated 22-slot barrier block (isolated from GDN bar_base)
    uint64_t pe_in;           // $pe [M, pe_dim] FP32
    uint64_t pe_q, pe_s;      // scratch [M, pe_dim] Q8 + [M, pe_dim/32] FP32
    uint64_t ple_kw, ple_ks;  // ple_key [hc*d, pe_dim] Q8/Q4A8
    uint64_t ple_vw, ple_vs;  // ple_value [d, pe_dim] Q8/Q4A8
    uint64_t ple_pk, ple_pv;  // scratch [M, hc*d], [M, d] FP32
    uint64_t ple_nw, ple_pg;  // ple_norm_key [2, hc, d], scratch pg [M, hc*d]
    uint64_t ple_cnw, ple_pn; // ple_norm_conv [hc, d], scratch pn [M, hc*d]
    uint64_t ple_cw, ple_hist;// ple_conv1d [hc*d, K], hist [hc*d, (K-1)*dil]
    uint64_t ple_snap;        // LumoTree snapshot VA (0 = none)
    uint32_t hc, d, pe_dim, ple_k;
    uint32_t ple_dil;
    float eps;
    uint32_t pad0, pad1;
};
static_assert(std::is_trivially_copyable<PleVerifyDesc>::value, "PleVerifyDesc POD");

// Straight-line GQA block descriptor:
// hc_attn_pre -> (Q || K || V) -> QkNormRopeKv -> PagedKvStore -> FlashDecodeGqa -> GatedNorm+Q8
// -> attn_output -> [optional ArTile] -> fused(HcPost + hc_ffn_norm_q8) -> hc_ffn_down -> hc_ffn_up_reduce_q8_sub4.
struct alignas(16) GqaStraightDesc {
    uint64_t hc_buf;          // $hc [hc, d] FP32 (in/out)
    uint64_t bar_base;        // 10 contiguous 128-byte barrier slots
    HcSiteDesc hc_attn;
    HcSiteDesc hc_ffn;
    uint64_t acq, acs;        // [d] Q8 + [d/32] FP32
    uint64_t q_w, q_s;        // attn_q [q_rows, d] Q8 (q_rows = 2*qh*hd if gated_q else qh*hd)
    uint64_t k_w, k_s;        // attn_k [kvh*hd, d] Q8
    uint64_t v_w, v_s;        // attn_v [kvh*hd, d] Q8
    uint64_t qg_out, k_out, v_out;
    uint64_t q_nw, k_nw, inv_freq;
    uint64_t k_cache, v_cache, page_table;
    uint64_t attn_out;        // [qh*hd] FP32
    uint64_t oq, os;          // [qh*hd] Q8 + FP32 scales
    uint64_t o_w, o_s;        // attn_output [d, qh*hd] Q8
    uint64_t mo;              // [d] FP32
    uint64_t ar_desc;         // optional ArTileDesc*
    uint64_t fcur, fcq, fcs;  // FFN inputs
    uint64_t efq, efs;        // optional Sub4Activation
    uint32_t q_heads, kv_heads, head_dim, rot_dim;
    uint32_t page_tokens, gqa_group, q_head_off, gated_q;
    uint32_t ar_idx, pos;     // pos passed in kernarg+8; ar_idx = index in ar_host
    float scale, eps;
    uint64_t prof_va;
    uint64_t hc_ss_va;        // optional [hc] FP32 precomputed sum-of-squares from prior MoE (0 = compute in-kernel)
};
static_assert(std::is_trivially_copyable<GqaStraightDesc>::value, "GqaStraightDesc POD");

// Straight-line MoE FFN block descriptor:
// (Router || ShGate || ShUp) -> Wave64 DPP Top-K -> Fused(Gate+Up -> SiLU*Up -> Q4/Q8)
// -> Fused(Down + ShDown + WeightedCombine in registers!) -> ArTile -> HcPost.
struct alignas(16) MoeStraightDesc {
    uint64_t hc_buf;          // $hc [hc, d] FP32 (in/out)
    uint64_t bar_base;        // 6 contiguous 128-byte barrier slots
    uint64_t li_ffn;          // hc_ffn li (inject sits at li_ffn + hc_rank)
    uint64_t fcur, fcq, fcs;  // [d] FP32, [d] Q8, [d/32] FP32
    uint64_t efq, efs;        // [d/2] int4, [2*d/32] FP32 (when routed_fmt == 0 Q4Dot8)
    // Routers
    uint64_t rtr_w, rtr_b;    // ffn_gate_inp [experts, d] FP32 + optional bias
    uint64_t rtr_lg;          // scratch [experts] FP32
    uint64_t ids, wt;         // scratch [top_k] u32, [top_k] FP32
    uint64_t shg_w;           // optional ffn_gate_inp_shexp [1, d] FP32 (0 = no shared gate)
    uint64_t sh_wt;           // scratch [1] FP32
    // Routed experts (Q4Dot8)
    uint64_t eg_w, eg_s;      // ffn_gate_exps [experts, ff_local, d]
    uint64_t eu_w, eu_s;      // ffn_up_exps   [experts, ff_local, d]
    uint64_t ed_w, ed_s;      // ffn_down_exps [experts, d, ff_local]
    uint64_t eq, es;          // scratch [top_k, ff_local/2] int4 + [top_k, 2*ff_local/32] FP32
    uint64_t eg_w_stride, eg_s_stride;
    uint64_t ed_w_stride, ed_s_stride;
    // Shared expert (Q8Dp4a, optional: sh_ff > 0)
    uint64_t sg_w, sg_s;      // ffn_gate_shexp [sh_ff, d] Q8
    uint64_t su_w, su_s;      // ffn_up_shexp   [sh_ff, d] Q8
    uint64_t sd_w, sd_s;      // ffn_down_shexp [d, sh_ff] Q8
    uint64_t xq, xs;          // scratch [sh_ff] Q8 + [sh_ff/32] FP32
    // Output + AllReduce
    uint64_t fo;              // scratch [d] FP32
    uint64_t ar_desc;         // optional ArTileDesc*
    uint32_t d, ff_local, sh_ff, experts;
    uint32_t top_k, hc, hc_rank, router_flags;
    float router_scale, eps;
    uint32_t ar_idx, pad0;
    uint64_t prof_va;
    uint64_t hc_ss_va;        // optional [hc] FP32 sum-of-squares output written in AR+HcPost epilogue for next layer
};
static_assert(std::is_trivially_copyable<MoeStraightDesc>::value, "MoeStraightDesc POD");

// Straight-line LM Head persistent super-kernel:
// Optional HC pre-mix (hc > 1) -> LDS-cached MUBUF dwordx4 LM-head GEMV with in-register argmax (ZERO logits HBM write!)
// -> 1-WG final argmax writing io.next (int32) and io.reserved[11] (float best_val at +52 B from out_next).
struct alignas(16) HeadStraightDesc {
    uint64_t hc_buf;          // $hc [hc, d] FP32
    uint64_t bar_base;        // 4 contiguous 128-byte barrier slots
    HcSiteDesc hc_out;        // output_hc_* (hc > 1)
    uint64_t hcq, hcs;        // [d] Q8 + [d/32] FP32
    uint64_t lm_w, lm_s;      // output.weight [vocab_local, d] Q8
    uint64_t part_val;        // scratch [256] FP32 (reuse logits_va!)
    uint64_t part_idx;        // scratch [256] u32  (reuse logits_va + 1024!)
    uint64_t out_next;        // &io.next (int32; best_val written at +52 bytes = io.reserved[11])
    uint32_t vocab_local;     // this rank's rows of output.weight
    uint32_t row0;            // global token id offset (s.head_row0)
    uint32_t d;
    float eps;
    uint64_t hc_ss_va;        // optional [hc] FP32 precomputed sum-of-squares from last MoE
    uint64_t peer_pair[4];    // per-rank BAR0 mailbox [2][tp_n] of ArgmaxPair (8 B each, bank = epoch & 1)
    uint64_t peer_flag[4];    // per-rank BAR0 flag [tp_n] (u32 epoch)
    uint32_t me, tp_n;        // this rank index and total TP ranks (<= 1 = local only)
};
static_assert(std::is_trivially_copyable<HeadStraightDesc>::value, "HeadStraightDesc POD");

}  // namespace vegajet::vm
