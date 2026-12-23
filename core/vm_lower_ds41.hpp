// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-V4.1-Flash-1214 token-plan lowering (decode, M = 1) and the plan-derived byte / coverage report.
//
// Input is the checkpoint itself (a SafetensorsSet: config + tensor headers, no payload is read), never a model name:
// every dimension comes from config.json, every per-layer fact (ratio, KV / index source, Engram, expert count) from
// config lists and from the tensors a block actually carries (models/ds41_names). Output is a TokenPlan in the same
// vocabulary as the other VM lowerings (core/vm_layer_program.hpp) with every op annotated (role, io), so the
// engine's binder, the dataflow analyzer and the budget checks treat it like any other family.
//
// Launch program per backbone layer (value names layer-local, '$' token-global):
//   [Engram]  Engram  EngramRows -> QuantizeF32 -> GemvQ8Dp4a engram_kv -> EngramGate -> EngramDelta   (layers 1, 14)
//   [Index]   Index   GemvQ8Dp4a indexer.attn_q_b + indexer.proj -> IndexerScore -> IndexerTopK           (index sources)
//   Attn      Mla     HcNorm -> GemvF32 hc_attn_fn -> HcReduce -> RmsF32 attn_norm
//                     -> GemvQ8Dp4a q_a, kv -> RmsF32 q_norm, kv_norm (+ rope) -> GemvQ8Dp4a q_b -> QkNormRopeKv(q)
//                     -> [KPoolGate compressor + norm/rope] -> PagedKvStore (window ring [+ compressed])
//                     -> LatentAttention (window 128 + selected compressed, sinks) -> QuantizeF32
//                     -> GemvQ8Dp4a o_a (grouped) -> GemvQ8Dp4a o_b -> ArTile -> HcPost
//   Ffn       Ffn     HcNorm -> GemvF32 hc_ffn_fn -> HcReduce -> RmsF32 ffn_norm -> GemvF32 router -> MoeRouterTopK
//                     -> QuantizeF32 -> {routed gate/up (VJ_Q2_DOT8), shared gate/up} -> ActMulQ8 (swiglu limit)
//                     -> {routed down (VJ_Q3_DOT8), shared down} -> MoeExpertCombine -> ArTile -> HcPost
// plus the head launch and the three DSpark blocks (mtp.K, window-only MLA + 128-expert top-3 MoE).
//
// What the VM cannot run yet is NOT papered over: it is listed in TokenPlan::missing with the layers that need it
// (mHC Sinkhorn residual mixing, the sqrtsoftplus router, the grouped output projection, two-level candidate
// selection). Opcodes that exist but whose math is the HY4 form are listed as `fit_unverified` in the report.
#pragma once

#include "core/safetensors_reader.hpp"
#include "core/vj_ds41_day1_guards.hpp"
#include "core/vm_layer_program.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vegajet::vmplan {

enum class Ds41Recipe : uint8_t { Verbatim, B, BTrunkW4, DTrunkW4 };
const char* recipe_name(Ds41Recipe r);
bool parse_recipe(const std::string& s, Ds41Recipe* out);

struct Ds41Tensor {
    uint64_t rows = 0, cols = 0;   // logical (an I8-packed FP4 weight has cols = 2 x stored)
    uint64_t src_bytes = 0;        // weight + scale companion as stored
    std::string dtype;
};

struct Ds41LayerSpec {
    int id = -1;                   // backbone layer, or MTP index when mtp
    bool mtp = false;
    int ratio = 0;
    bool kv_source = false, index_source = false, engram = false;
    ::ds41::guards::MlaShape shape = ::ds41::guards::MlaShape::WindowOnly;
    std::map<std::string, Ds41Tensor> t;   // role -> tensor (non-expert)
    uint32_t experts_present = 0;
    uint32_t packed_router_rows = 0;  // effective per-layer kept experts / pack router rows (0: checkpoint n_experts)
    Ds41Tensor expert[3];                  // gate (w1), down (w2), up (w3) of one expert
    bool fitq_signed = false;
    uint32_t fitq_format = 0;              // opt-in routed bank; 0 preserves standard lowering
};

// w29 Trap 6: per-kernel A/B toggles (Rule #4). The backbone kernels default to on; VJ_DS41_<X>=0 turns that standalone
// kernel into the in-launch fallback (or a named gap in TokenPlan::missing when no fallback runs), never a silent skip.
// VJ_DS41_DSPARK is opt-in (default 0) so the Raw M=1 / backbone-only path is untouched unless explicitly requested.
struct Ds41Toggles {
    bool hc = true;      // VJ_DS41_HC      hc_split / hc_pre / hc_post standalone mHC kernels
    bool aux = true;     // VJ_DS41_AUX     f32_to_bf16 casts (feed the ring write and wo_a)
    bool olora = true;   // VJ_DS41_OLORA   grouped wo_a
    bool kvring = true;  // VJ_DS41_KVRING  sliding-window KV ring write
    bool router = true;  // VJ_DS41_ROUTER  sqrtsoftplus / noaux_tc router
    bool cand = true;    // VJ_DS41_CAND    two-level candidate select / apply
    bool dspark = false; // VJ_DS41_DSPARK=1 the DSpark (MTP) blocks (default 0: Raw M=1 untouched)
    // VJ_DS41_DSPARK_FAST_DRAFT=1 (opt-in, default 0): mark every mtp.0/1/2 launch for the single pre-baked
    // AGENT/SYSTEM-fenced AQL replay (lean <=40 VGPR 6-wave W4/Q3 draft kernels, zero host waits between stages,
    // balanced 3-way striped 32K FR-Spec draft head 10944/10944/10880). Off keeps the standard DSpark plan unchanged.
    bool dspark_fast_draft = false;
    bool dspark_shard_attn = false;  // VJ_DS41_DSPARK_SHARD_ATTN: group-aligned Ultra V3 TP3 only
    bool dspark_straight = false;  // VJ_DS41_DSPARK_STRAIGHT=1: draft tiles with the VM's activation/weight ABI
    bool dspark_ultra_v2 = false;     // opt-in exact, staged projection and draft head kernels
    bool dspark_ultra_v6 = false;     // full-width five-query WOA / OB
    bool dspark_ultra_v5 = false;     // X-fast TP3 MoE on the V3 proposal schedule
    bool dspark_v4 = false;           // opt-in V4 fusions on the V3 proposal schedule
    bool dspark_markov_conf = false;  // rank-256 V3 confidence side WG
    bool dspark_ultra_v3 = false;     // opt-in VJ_DS41_DSPARK_ULTRA_V3=1: V3 kernels + fused packets
    bool dspark_ultra_draft = false;  // VJ_DS41_DSPARK_ULTRA_DRAFT=1: batch independent attention queries on the straight path
    // VJ_DS41_DSPARK_HEAD_Q2=1 (opt-in, default 0): pack a separate zero-LUT VJ_Q2_DOT8 (g=64) copy of the global
    // head rows for the DSpark draft head only; the target verify head stays on its original lossless image.
    bool dspark_head_q2 = false;
    // VJ_DS41_DSPARK_W4_MTP=1 (opt-in, default 0): transcode the mtp.0/1/2 verbatim FP8 wq_a / wkv / wo_a and
    // mtp.0.main_proj to VJ_Q4_DOT8 at upload time and drop the source FP8 images.
    bool dspark_w4_mtp = false;
    // VEGAJET_DSPARK_MAX_EXPERTS (default 3 = off, allowed 1..3): cap DSpark mtp.0/1/2 routed experts only.
    // The trailing router slot is emitted as expert_id = -1 / weight = 0 and the kept weights renormalise to route_scale.
    uint32_t dspark_max_experts = 3;
    // VJ_DS41_DSPARK_Q2_EXPERTS=1 (opt-in, default 0): transcode the mtp.0/1/2 routed experts (w1/w2/w3) from
    // Recipe D VJ_Q3_DOT8 to zero-LUT VJ_Q2_DOT8 (g=64, no FWHT) at upload and dispatch the vj_ds41_k7_q2 path
    // strictly for mtp.0/1/2; backbone layers 0..39 and the target verify head stay untouched.
    bool dspark_q2_experts = false;
    // VJ_DS41_ENGRAM  the two-region io_uring Engram layers. Auto-cleared by bring-up when the pack stores no external
    // Engram table (ds41-twin2), so no Engram launch is planned for tensors the pack does not carry.
    bool engram = true;
    // VJ_DS41_K7_MOE  Opus Spec 1 unified k=7 Q3+W4 MoE (vj_ds41_k7_moe.hsaco). OPT-IN (default false, unlike the toggles above) so
    // it can be A/B-ed one lever at a time. While the plan binder is not wired the lowering reports a named gap (see lower_ds41).
    bool k7_moe = false;
    // VJ_DS41_TRUNK_GEMV (default OFF, opt-in "1"): the backbone MLA trunk GEMVs (wq_a, wkv, wq_b, wo_b, engram_kv) leave the
    // vj_vm_mla_block bytecode and run as standalone vj_ds41_trunk_gemv_b dispatches (6-wave, <= 40 VGPR). Off: the plan is
    // byte-for-byte the v1 plan.
    bool trunk_gemv = false;
    bool trunk_ultra = false;     // VJ_DS41_TRUNK_ULTRA=1: 4 rows/WG for narrow non-Split-K trunk launches
    bool shard_engram_kv = false; // VJ_DS41_SHARD_ENGRAM_KV=1: output-row TP3 + FP32 BAR0 all-gather
    // VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 (default OFF, opt-in): umbrella over the TP3 Engram KV row shard and the fused
    // raw M=1 non-core tail (vj_ds41_tail_fused.hsaco). Off leaves every plan byte-for-byte unchanged.
    bool shard_engram_and_tail = false;
    bool tail_fuse = false;
    // VJ_DS41_FUSE_QKV (default OFF, opt-in "1", requires VJ_DS41_TRUNK_GEMV=1): fuse the attention trunk's wq_a and
    // wkv projections (Q8 dp4a, or W4A8 when VJ_DS41_QKV_W4 / VJ_DS41_TRUNK_ALL_W4 transcodes them) into one
    // vj_ds41_trunk_gemv_dual launch (WGs 0..grid_a-1 -> wq_a, grid_a..grid_a+grid_b-1 -> wkv) sharing the L2-cached
    // Q8 activation image: -40 launches on the 40-layer backbone. Off: unchanged plan.
    bool fuse_qkv = false;
    bool fuse_dual_qkv_rms = false;  // replaces the dual projection + RMS pair; uses 256-thread GEMV geometry
    bool fuse_dual_rms_v2 = false;   // VJ_DS41_FUSE_DUAL_RMS_V2=1: 128T ultra dual GEMV + vectorised RMS epilogue
    // VJ_DS41_ROUTER_GEMV  one standalone kernel replaces the k7 layer's RmsF32(ffn_norm) + GemvF32(ffn_gate_inp) pair.
    // OPT-IN (default false); only takes effect on a k7_layer.
    bool router_gemv = false;
    // VJ_DS41_ROUTER_FUSED=1: one single-pass vj_ds41_router_fused launch replaces the router_gemv + router pair
    // (RMS norm + router GEMV + sqrtsoftplus/noaux_tc Top-K -> fr, ids, wt). OPT-IN (default false); only on a k7_layer.
    bool router_fused = false;
    // VJ_DS41_ROUTER_136_ULTRA=1: Recipe-D 136-expert / top-6 / no-top-p / uncapped fused raw-logits + Wave64
    // DPP Top-6 launch (vj_ds41_router_136_ultra.hsaco). OPT-IN (default false); off leaves the plan unchanged.
    bool router_136_ultra = false;
    bool raw_sol_v2 = false; // VJ_DS41_RAW_SOL_V2: scalar-only stream and boundary schedules
    bool raw_wob_ar_overlap = false; // split the SOL BAR0 publish/receive across its two existing packets
    bool raw_mega = false;  // VJ_DS41_RAW_MEGA_FUSE: raw W4A4 + HC + BF16 Top-6
    bool raw_idx_fuse = false; // VJ_DS41_RAW_IDX_FUSE: fused raw M=1 idx fp4 + score + select
    // VJ_DS41_IKEY_MXFP4=1 (opt-in): store the CSA indexer keys (ikey) as packed MXFP4 rows (dim/2 E2M1 nibbles +
    // dim/32 UE8M0 scales = 68 B at dim 128) instead of the dequantised fp32 rows (512 B). The values are exactly
    // E2M1 * 2^k already, so every score / mask / top-512 selection is bit-identical. Writers become
    // vj_ds41_ikey_mx4_write (fp4 row mode 2), readers vj_ds41_idx_score_mx4 / vj_ds41_raw_idx_score_select_mx4 and
    // their batched _m / _m12 twins. The fused index tail and kv_comp_fused (fp32 ikey writers) are not used.
    bool ikey_mx4 = false;
    bool raw_650 = false;   // VJ_DS41_RAW_650GBS: scalar projection and K7 schedules
    bool router_super = false;   // VJ_DS41_ROUTER_SUPER: paired BF16 row waves and Top-6
    bool router_onepass = false;  // VJ_DS41_ROUTER_ONEPASS: one workgroup/wave per BF16 router row
    // VJ_DS41_HC_FUSED=1: replace the mHC pre launches (HcNorm + mixes + split + hc_pre + RMSNorm) with the fused
    // vj_ds41_hc_pre_fused kernel and the AllReduce + hc_post pair with vj_ds41_hc_post_ar_fused. Default 0 for A/B.
    bool hc_fused = false;
    // VJ_DS41_FUSE_BOUNDARY=1 (default OFF, opt-in "1"): fuse the Attn wo_b BAR0 AllReduce + Attn hc_post and the
    // following FFN hc_pre (mix + Sinkhorn + collapse + RMSNorm + activation image) into one
    // vj_ds41_hc_boundary_fused launch. Implies hc_fused on the layered plan, so it is a single A/B lever.
    bool fuse_boundary = false;
    // VJ_DS41_HC_MEGA=1: opt into the specialized Attn->FFN boundary on the supported raw TP3 geometry.
    bool hc_mega = false;
    // VJ_DS41_HC_MEGA_V2=1 (opt-in, default OFF): tile-resident boundary schedule. Implies the hc_mega
    // geometry and selects vj_ds41_hc_boundary_mega_v2.hsaco (never loaded unless this toggle is on).
    bool hc_boundary_v3 = false; // VJ_DS41_HC_BOUNDARY_V3: stage collapse on the AR producer
    bool hc_mega_v2 = false;
    // VJ_DS41_FUSE_ATTN_BOUNDARY=1 (default OFF, opt-in "1"): mirror the boundary fusion onto the FFN->Attn edge:
    // fuse the k7_down (or generic FFN) BAR0 AllReduce + FFN hc_post + the next layer's Attn hc_pre + RMSNorm + Q8
    // activation image into one hc_attn_boundary_fused launch. Implies hc_fused on the layered plan.
    bool fuse_attn_boundary = false;
    // VJ_DS41_K7_HC_POST=1: fuse the k7 layer's FFN hc_post into vj_ds41_k7_down's post-AllReduce epilogue (the
    // down kernel updates $hc in place from fo + fpost + fcomb), eliminating the standalone vj_ds41_hc_post launch.
    // OPT-IN (default false); only takes effect on a k7_layer with standalone mHC.
    bool k7_hc_post = false;
    // VJ_DS41_VERIFY_DEDUP (default ON once the weight-major expert-union CPU parity passed; =0/off/false/no
    // keeps serial verify as the A/B control for VEGAJET_DS41_VERIFY=2..6).
    bool verify_dedup = true;
    // VJ_DS41_K7_FUSE_Q=1: fold k7_quant into k7_gu (the work-group quantises fr fp32 into its LDS staging),
    // replacing the quant + gu pair with one launch per k7 layer. OPT-IN (default false); only on a k7_layer.
    bool k7_fuse_q = false;
    bool fitq_gu_fuse = false;
    bool fitq_down_h128 = false;
    bool fitq_raw_fuse_in = false;
    bool fitq_raw_fuse_bridge = false;
    bool fitq_raw_down_h128 = false;
    // VJ_DS41_K7_ULTRA=1: opt into the alternate fused Q3/W4 gate/up and standalone down kernels.
    bool k7_ultra = false;
    // VJ_DS41_K7_V3=1: raw K7 GU/down pair; implies fused input quant on eligible layers.
    bool k7_v3 = false;
    bool k7_v2 = false;  // VJ_DS41_K7_V2=1: bounded-LDS stripe schedule for raw K7
    // VJ_DS41_WOA_TP3 (default OFF, opt-in "1"): at TP > 1 on the replicated mixer, wo_a is row-sharded (32-aligned R strips of every
    // group) and wo_b K-sharded on the same strips, joined by one 5120-wide ArTile (core/ds41_woa_tp3.hpp). Off: the plan is unchanged.
    bool woa_tp3 = false;
    // VJ_DS41_SHARD_ATTN_TP3 (default OFF, opt-in "1"): at TP > 1 the replicated DS41 attention trunk is head-parallel:
    // ceil/floor head partition (64 -> 22/21/21) shards attn_q_b rows + q RoPE + csa_attn heads + the touched wo_a group
    // blocks / wo_b K blocks; the one wo_b ArTile AllReduce sums the exact partials (core/ds41_shard_attn_tp3.hpp).
    bool shard_attn_tp3 = false;
    // VJ_DS41_WOA_W4 (default OFF, opt-in "1"): transcode the native-FP8 grouped wo_a to the two-plane VJ_Q4_DOT8
    // image at upload time and dispatch olora_wo_a_w4_kernel (core/ds41_woa_w4.hpp). Off: verbatim FP8 image/kernel.
    bool woa_w4 = false;
    // VJ_DS41_QKV_W4 (default OFF, opt-in "1"): transcode the verbatim FP8 attention trunk wq_a / wkv (backbone and
    // mtp.N blocks) to the same two-plane VJ_Q4_DOT8 image at upload time and read it as W4A8 (GemvQ4A8 / trunk
    // kW4A8), dropping the source FP8 image. Off: FP8->Q8 image and GemvQ8Dp4a, unchanged.
    bool qkv_w4 = false;
    // VJ_DS41_TRUNK_ALL_W4 (default OFF, opt-in "1"): umbrella over woa_w4 + qkv_w4 that also transcodes the verified
    // verbatim-FP8 trunk matrix layers.1.engram.wkv to VJ_Q4_DOT8 at load time (layers.14.engram.wkv
    // deliberately stays FP8: cosine 0.9883 < 0.995). All source FP8 allocations are dropped after the transcode.
    bool trunk_all_w4 = false;
    // VJ_DS41_HC_PRE_FAST / VJ_DS41_HC_PRE_V2 (default OFF, opt-in "1"): decode fast paths for hc_pre_fused
    // (split-K mix rows + scratch-staged collapse; v2 adds parallel collapse/RMSNorm/quant). RMS pair selection
    // uses VJ_DS41_RMS_PAIR_FAST independently.
    bool hc_pre_fast = false;
    // VJ_DS41_HC_PRE_V2=1 (default OFF, opt-in): 24 mix-row WGs + 20 parallel collapse/RMSNorm/quant WGs.
    bool hc_pre_v2 = false;
    // VJ_DS41_RMS_QUANT (default OFF, opt-in "1", requires VJ_DS41_TRUNK_GEMV=1): the three tiny backbone attention RmsF32
    // launches (attn_norm + Q8_1, attn_q_a_norm + Sub4/Q8 quant, attn_kv_norm fp32) leave Kernel::Mla. attn_norm runs as
    // vj_ds41_rms_quant (or inside hc_pre_fused with VJ_DS41_HC_FUSED=1); the independent attn_q_a_norm + attn_kv_norm pair
    // runs as one 2-work-group vj_ds41_rms_quant_pair launch. Off: the plan is unchanged.
    bool rms_quant = false;
    // VJ_DS41_ROPE_FUSE=1: batch every independent csa rope_tail of a backbone layer (Q / K / index-Q / compressed
    // latent / index-K) into one vj_ds41_rope_tail_multi launch instead of one launch per tensor. Default 0 for A/B.
    bool rope_fuse = false;
    // VJ_DS41_FAST_PREFILL (default 0): opt-in large-M prefill suite (vj_prefill_gemm_q8 /
    // vj_mla_flash_prefill / vj_prefill_moe_q3_grouped). Off leaves the M = 1 decode plan untouched.
    bool fast_prefill = false;
    // VJ_DS41_RING_FUSE (default OFF, opt-in "1"): fuse the ring path's vj_ds41_f32_to_bf16 + window_ring_write_kernel
    // pair into one vj_ds41_ring_fuse dispatch (reads the fp32 KV row, bf16-rounds and ring-quantises in one launch).
    bool ring_fuse = false;
    // VJ_DS41_FUSE_ROPE_RING (default OFF, opt-in "1"): fuse the CSA layer's vj_ds41_rope_tail_multi + ring_fuse
    // pair into one vj_ds41_rope_ring_fused dispatch (one launch per backbone layer instead of two). Implies the
    // rope_fuse and ring_fuse paths on the layers it combines, so it is usable as a single A/B lever.
    bool fuse_rope_ring = false;
    // VJ_DS41_FUSE_ATTN_CHAIN=1: W4A4 wq_b rotates Q before storing it; disjoint WGs do KV/side RoPE + ring write.
    bool fuse_attn_chain = false;
    // VJ_DS41_FUSE_WO_Q=1 (default 0): fold the standalone vj_ds41_quant_aux launch between the TP=3 wo_a and wo_b
    // trunk GEMV into wo_b's prologue (vj_ds41_trunk_gemv_b quantises the fp32 o_a row in LDS), one launch less per
    // attention layer. Only takes effect with VJ_DS41_WOA_TP3=1 and VJ_DS41_TRUNK_GEMV=1.
    bool fuse_wo_q = false;
    // VJ_DS41_HEAD_Q2_SCREEN=1 (default OFF, opt-in): two-stage lossless 2-bit screening LM head for the
    // target LM head (Raw M=1 and M=4..6 target verify). Stage 1 (vj_ds41_head_q2_screen) streams the
    // sharded VJ_Q2_DOT8 head and emits top-256 candidates per position; stage 2 (vj_ds41_head_rescore)
    // re-scores only those 256 rows against the exact VJ_Q4_DOT8/FP16 head and runs the BAR0 argmax.
    bool head_q2_screen = false;
    // VJ_DS41_FAST_HEAD (default 0): opt-in standalone straight LM head (ops/kernels/vj_ds41_head.hip): one launch
    // for RmsF32(output_norm) -> Q8_1 -> output.weight W4 GEMV -> local argmax -> 8-byte BAR0 tropical argmax.
    // Off leaves the vj_vm_attn_block bytecode head launch untouched.
    bool fast_head = false;
    // VJ_DS41_FAST_MISC (default 0): opt-in warp-coalesced vj_ds41_fp4_row_fast and cached-key
    // vj_ds41_idx_select_fast kernel variants in vj_ds41_csa.hsaco. Off keeps the original kernels.
    bool fast_misc = false;
    // VJ_DS41_ZERO_VM_BLOCKS=1 (default OFF, opt-in): replace the last tiny bytecode ops left inside
    // vj_vm_ffn_block / vj_vm_mla_block / vj_vm_index_block / vj_vm_engram_block with standalone <=40 VGPR
    // dispatches: router logits (vj_ds41_router_logits), fused trunk quant (FUSE_WO_Q / trunk_gemv_b), index
    // GEMVs (trunk_gemv_b), quant / RMS aux kernels, and the standalone LM head. Implies VJ_DS41_TRUNK_GEMV=1
    // on the trunk / index / engram paths; the default plan is unchanged.
    bool zero_vm_blocks = false;
    bool kv_comp_fuse = false;
    bool fuse_router_logits_r3k6 = false;  // VJ_DS41_FUSE_ATTN_PRE: raw FFN logits + Sol R3/K6, not legacy ROUTER_FUSED
    // VEGAJET_DS41_TOPP (default 0 = off): dynamic nucleus top-p tail-expert skip. A value in (0, 1) (e.g. 0.92)
    // truncates the router's sorted top-k to the smallest prefix reaching top_p * total mass, keeping min_k = 4
    // (min(top_k, 4)) and at most top_k (6 on the backbone) experts, and renormalises the kept weights. Inactive
    // tail slots are emitted as expert_id = -1 / weight = 0 and skipped by vj_ds41_k7_gu + vj_ds41_k7_down.
    float topp = 0.0f;
    // VEGAJET_DS41_MAX_EXPERTS (default 6, allowed 1..6): hard cap on routed experts per token in BOTH raw M=1
    // plan routers (standard + fused) and batched verify. Slots >= max_experts are emitted as expert_id = -1 /
    // weight = 0 and kept weights are renormalised to route_scale; the k7 / verify kernels skip those slots.
    uint32_t max_experts = 6;
    // VJ_DS41_HYBRID_Q2_LAYERS=<csv> (default empty): backbone layers whose routed w1/w3 (gate/up) are transcoded
    // from Recipe D VJ_Q3_DOT8 to VJ_Q2_DOT8 at upload and dispatched to vj_ds41_k7_q2.hsaco; w2 stays Q3.
    std::vector<int> hybrid_q2_layers;
    // VJ_DS41_Q2_MOE_LAYERS uses the fused Q8-input ABI and batched verifier.
    std::vector<int> q2_moe_layers;
    bool q2_down = false;
    bool verify_trunk_mega = false;  // expose shard WoB quant without forcing all zero-VM rewrites
};
// Reads the VJ_DS41_* variables ("0" / "off" / "false" disables the default-on toggles; VJ_DS41_DSPARK, VJ_DS41_HC_FUSED,
// VJ_DS41_FUSE_BOUNDARY, VJ_DS41_FUSE_ATTN_BOUNDARY, VJ_DS41_ROPE_FUSE, VJ_DS41_RING_FUSE and VJ_DS41_FUSE_ROPE_RING are opt-in: only explicit truthy spellings enable them). `getenv` is injectable.
Ds41Toggles ds41_toggles_from_env(const char* (*getenv_fn)(const char*) = nullptr);
// Parse VJ_DS41_HYBRID_Q2_LAYERS: comma/range list of non-negative backbone layer ids ("1,3,6" / "1-3,7")
// or `auto<N>` (the N cleanest layers from Q2_SENSITIVITY_REPORT min(w1, w3), N=1..40; e.g. auto12/auto16/auto20).
std::vector<int> parse_hybrid_q2_layers(const std::string& csv);
// VJ_DS41_FAST_PREFILL == 1/on/true/yes (unset or 0/off/false/no disables).
bool ds41_fast_prefill_on(const char* (*getenv_fn)(const char*) = nullptr);

struct Ds41Spec {
    ::ds41::guards::Ds41Config cfg;
    Ds41Toggles toggles;
    std::string model;
    uint32_t hidden = 0, heads = 0, head_dim = 0, rope = 0, q_lora = 0, o_lora = 0, o_groups = 0, window = 0;
    uint32_t idx_heads = 0, idx_dim = 0, idx_topk = 0, hc = 0, top_k = 0, n_experts = 0, mtp_top_k = 0, mtp_n_experts = 0;
    uint32_t engram_cols = 0, engram_head_dim = 0, vocab = 0;
    // DSpark (mtp.K) head wiring (w29 Trap 5): the target layers whose ATTENTION INPUT h.mean(dim=2) is tapped
    // (ascending layer order), the Markov head rank (256) and the draft filler noise token id (128799).
    uint32_t dspark_markov_rank = 0, dspark_noise_token_id = 0;
    std::vector<int> dspark_target_layer_ids;
    float swiglu_limit = 0, route_scale = 0;
    int candidate_source = -1;   // candidate_source_layer_id (two-level selection), -1 = off
    uint32_t cand_topk_blocks = 0, cand_block_size = 0;   // candidate_topk_blocks / candidate_block_size
    uint32_t hc_iters = 0;                                // hc_sinkhorn_iters
    float hc_eps = 1e-6f;                                 // hc_eps
    bool norm_topk_prob = false;                          // router renormalises the selected weights
    std::vector<Ds41LayerSpec> layers;     // selected backbone layers, then selected MTP blocks
    std::map<std::string, Ds41Tensor> global;
    // loader name-map audit over the WHOLE checkpoint (not just the selection)
    uint64_t n_tensors = 0, n_classified = 0, n_vision = 0, n_scales = 0, n_scales_resolved = 0;
    std::map<std::string, uint64_t> per_group;
    std::vector<std::string> unknown;      // names the map did not recognise (first 16)
    std::vector<int> selection_backbone, selection_mtp;
};

// Effective routed-expert count for one block: the pack's per-layer kept bank count when known
// (packed_router_rows set from the pack router/manifest), else the checkpoint's scalar n_experts.
inline uint32_t layer_kept_experts(const Ds41Spec& spec, const Ds41LayerSpec& layer) {
    if (layer.mtp) return spec.mtp_n_experts ? spec.mtp_n_experts : spec.n_experts;
    return layer.packed_router_rows ? layer.packed_router_rows : spec.n_experts;
}

// True when `layer` is listed in spec.toggles.hybrid_q2_layers.
bool ds41_hybrid_q2_layer(const Ds41Spec& spec, int layer);

// Config keys are read through an alias table: the HF-style spelling (text_config: hidden_size, num_hidden_layers, ...) and the
// checkpoint's own inference/config.json spelling (dim, n_layers, ...) are both accepted, the first one present wins.
// `layers` / `mtp`: comma lists with ranges ("0,2-9", "all", "none"). A layer the checkpoint does not carry is an error.
bool load_ds41_spec(const SafetensorsSet& s, const std::string& layers, const std::string& mtp, Ds41Spec& out,
                    std::string* err);

bool expand_dspark(TokenPlan& plan, std::string* why, uint32_t verify_rows = 0);
TokenPlan lower_ds41(const Ds41Spec& spec, Ds41Recipe recipe, uint32_t tp);

// True when the token mixer runs whole on every rank at this TP (TokenPlan::replicate_mixer): always for tp > 1 unless
// VEGAJET_REPLICATE_MIXER=0 is set AND the geometry divides evenly (o_groups, heads, o_groups * o_lora, heads * head_dim all by tp).
// DS41 has o_groups = 8, so TP=3 always replicates (8 % 3 = 2).
bool ds41_replicate_mixer(const Ds41Spec& spec, uint32_t tp);

// Sets Launch::flags |= vm::Sub4Activation on every QuantizeF32 / ActMulQ8 / ArResRmsQ8 whose consumers are all Dot8-family
// GEMVs (the int4 activation GemvQ4Dot8 reads); a value read by both families is appended to `conflicts`.
void assign_activation_formats(TokenPlan& p, std::vector<std::string>* conflicts);

struct Ds41LayerReport {
    int layer = -1;
    bool mtp = false, lowered = false;
    uint32_t kept_experts = 0;  // effective routed experts for this block (Recipe E ragged / Recipe D 136)
    std::string cls;
    int ratio = 0;
    bool has_indexer = false, has_engram = false;
    uint32_t launches = 0, barriers = 0;
    std::map<std::string, uint32_t> ops;
    uint32_t generic_fallbacks = 0, bad_descriptors = 0, kernel_gaps = 0;
    std::vector<std::string> problems;
    // per-token bytes (M = 1), whole model / critical rank
    uint64_t b_attn = 0, b_indexer = 0, b_compressor = 0, b_router = 0, b_routed = 0, b_shared = 0, b_hc = 0,
             b_engram = 0, b_norms = 0, total = 0, rank0 = 0;
    std::string fmt_routed, fmt_trunk;
};

struct Ds41Report {
    std::string model, source, recipe;
    uint32_t tp = 3, kept_experts = 0;
    std::vector<Ds41LayerReport> layers;   // backbone
    std::vector<Ds41LayerReport> mtp;      // DSpark blocks
    uint32_t head_launches = 0;
    uint64_t head_bytes = 0, head_rank0 = 0, dspark_extra = 0, dspark_extra_rank0 = 0;
    std::map<std::string, uint32_t> head_ops;
    uint32_t launches = 0, generic_fallbacks = 0, bad_descriptors = 0;
    uint64_t total = 0, rank0 = 0;
    std::vector<std::string> missing;      // hard gaps (TokenPlan::missing, with layer counts)
    std::vector<std::string> fit_unverified;
    std::string guards_config, straight_text;
    uint32_t straight_total = 0, straight_ok = 0;
    bool lowered_all() const;
};

Ds41Report analyze_ds41(const Ds41Spec& spec, const TokenPlan& plan, Ds41Recipe recipe, uint32_t tp,
                        uint32_t kept_experts);
std::string report_json(const Ds41Report& r);   // schema "ds41-plan/1"
std::string report_text(const Ds41Report& r);   // human table + gate verdict

// Audit of every standalone vj_ds41_trunk_gemv_b dispatch (tag kTagTrunkGemv) in a lowered TokenPlan: per-call
// geometry / opcode / image bytes, the replicated-across-all-TP-ranks verdict (from TokenPlan::replicated_roles),
// and the FP8->W4 freed bytes. Used by the engine's trunk_audit summary log and the CPU parity test.
struct TrunkAuditCall {
    int32_t layer = -1;
    bool mtp = false;
    std::string role, opcode;   // opcode: "W4A8" (GemvQ4A8), "W4A4" (GemvQ4Dot8) or "Q8" (GemvQ8Dp4a)
    uint64_t rows = 0, cols = 0, bytes = 0, freed_bytes = 0;
    bool replicated = false;
};
struct TrunkAuditRole {
    std::string role, opcode;
    uint32_t calls = 0;
    bool replicated = true;
    std::vector<int32_t> layers;
    uint64_t bytes_each = 0, total_bytes = 0, total_freed = 0;
};
struct TrunkAudit {
    uint32_t tp = 0, total_calls = 0, replicated_calls = 0;
    uint64_t total_bytes = 0, total_freed = 0, wq_b_bytes = 0;
    std::vector<TrunkAuditCall> calls;
    std::vector<TrunkAuditRole> roles;
    std::string text;
};
TrunkAudit audit_trunk_gemv_b(const Ds41Spec& spec, const TokenPlan& plan, Ds41Recipe recipe, uint32_t tp);

// `vegajet plan <checkpoint> --plan-only` / `vj_vm_plan_probe <checkpoint> --ds41`: open the checkpoint (headers only), lower
// the selected layers and print the table. Flags: --layers LIST | --mtp LIST | --slice realslice|mini13 (presets)
// --recipe verbatim|b|b-trunk-w4 (default b-trunk-w4)  --tp N (default 3)  --kept-experts N (default 160)
// --plan-json FILE  --quiet.  Exit 0 when every selected layer lowered with 0 fallbacks and 0 bad descriptors, 1 otherwise,
// 2 on usage / unreadable checkpoint.
int ds41_plan_cli(const std::vector<std::string>& args);

}  // namespace vegajet::vmplan
