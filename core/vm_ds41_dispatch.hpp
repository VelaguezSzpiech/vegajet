// SPDX-License-Identifier: AGPL-3.0-only
// Standalone dispatches of the DeepSeek-V4.1-Flash-1214 token plan (vmplan::Kernel::Ds41*): by-value kernarg images of
//   vj_ds41_hc.hsaco                 mHC split + Sinkhorn, hc_pre, hc_post, f32 -> bf16
//   vj_router_r{R}k{K}.hsaco         sqrtsoftplus + noaux_tc + norm_topk_prob router (R = ceil(experts / 64), K = top-k)
//   vj_mla_olora_mt{1,2,4,8}.hsaco   block-diagonal grouped wo_a (o_groups x o_lora_rank)
//   vj_mla_kv_ring.hsaco             sliding-window KV ring write, window ++ compressed index build, kv-source gather
//   vj_ds41_cand.hsaco               two-level candidate selection (level-one block top-k, level-two mask)
// Pure functions in the style of core/vm_ling_dispatch.hpp: no device, no backend. The layouts are the explicit
// parameters of the kernels' device entry points (checked against llvm-readelf --notes in tests/test_vm_ds41_dispatch).
// Kernels whose by-value arguments carry a per-token position (ring write, index build) report the byte offset of that
// field in `pos_offset` (0xffffffff: none); a launch whose position changes per token must patch it before each token.
#pragma once

#include "ops/kernels/vj_ds41_router_onepass.hpp"
#include "ops/kernels/vj_ds41_fitq_dynk.hpp"

#include "core/vm_ling_dispatch.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_fitq_shared_fused_abi.hpp"
#include "ops/kernels/vj_ds41_tail_abi.hpp"
#include "ops/kernels/vj_ds41_raw_idx_score_select.hpp"
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_mla_attn_abi.hpp"

#include <array>
#include <functional>
#include "ops/kernels/vj_ds41_verify_micro_batch.hpp"
#include <cstdint>
#include <string>
#include <string_view>

namespace vegajet::kfd { struct AqlPrebakedDispatch; }
namespace vegajet::vmplan { struct Launch; }
namespace vegajet::vmengine { struct BatchDispatch; }
namespace vjds41routerv2 { struct LogitsArgs; }
namespace vjds41routerv3 { struct Top6Args; }

namespace vegajet::vmds41 {

// Independent audited ABIs. H128 emits per-block scales; GEMV needs a globally
// scaled activation and its signed sum. These are NOT a directly chainable pair.
// Serial per-token scratch: inverse down result first, rotated down,
// gate/up/SwiGLU, then aligned Q8 frames (headers at 8 mod 16).
inline constexpr uint64_t kFitqScratch = 2*6*5120*4 + 3*6*768*4 + 5136 + 6*784;
inline constexpr uint64_t kFitqBatchScratch = 12*kFitqScratch + 72*56;
inline constexpr const char* kTagFitq = "fitq_t3";
inline constexpr unsigned kFitqGuStage = 7; // replaces stages 1 and 2
inline constexpr unsigned kFitqDownH128Stage = 8; // scalar routed down + inverse (5 and 6)
inline constexpr unsigned kFitqBatchDownStage = 9; // Group table, not scalar ids
inline constexpr unsigned kFitqBatchGuStage = 10; // Group table, stages 1+2
inline constexpr unsigned kFitqBatchBridgeStage = 11; // stages 3+4
inline constexpr unsigned kFitqScalarBridgeStage = 12; // same slot-local ABI, six scalar slots
inline constexpr unsigned kFitqRawGuStage = 13;   // fr -> gate and up
inline constexpr unsigned kFitqRawDownStage = 14; // gate and up -> combine input
inline constexpr unsigned kFitqRawDownH128Stage = 15; // scalar bridge frames -> combine input
inline constexpr const char* kFitqRawDownH128 = "vj_ds41_fitq_raw_down_h128";
inline constexpr const char* kFitqBatchGu = "vj_ds41_fitq_t3_gu_m";
inline constexpr const char* kFitqBatchGuG37 = "vj_ds41_fitq_t3_gu_m_g37";
bool fitq_gu_m12_g37_on();
const char* fitq_scalar_gu_object();
inline constexpr const char* kFitqBatchBridge = "vj_ds41_fitq_gu_bridge_m";
inline constexpr const char* kFitqW4GuAct = "vj_ds41_fitq_w4_gu_act";
inline constexpr const char* kFitqW4GuRetile = "vj_ds41_fitq_w4_gu_act_retile";
inline constexpr unsigned fitq_batch_steps(bool h128, bool fused_gu = false, bool fused_act = false,
                                            bool fused_shared = false) {
    // VJ_DS41_SHARED_COMBINE_FUSED=1 folds w4_pack + w4_gu_act into one shared-GU step.
    return (h128 ? 12 : 13) - (fused_gu ? 2 : 0) - unsigned(fused_act) - unsigned(fused_shared); // includes AR
}
// VJ_DS41_SHARED_COMBINE_FUSED=1 (opt-in, default OFF): fused shared-expert verify path.
bool fitq_shared_fused_on();
struct FitqRoute {
    uint64_t gate, up, down, x, ids, scratch;
    uint32_t experts, m = 1;
    // Rung 2a (VJ_DS41_RAW_DYNK_MIN): router FP32 weights + policy. abi == 0: stock route.
    uint64_t weights = 0;
    fitq_dynk::Policy dynk{0u, 1.f, 1u, 0u};
    // VJ_DS41_Q2_ROUTED_OVERLAY / VJ_DS41_Q2_REPACK_AT_LOAD (bounded-quality): gate/up/down are
    // VJ_Q2G64 banks (vj_ds41_q2_ffn.hpp strides, sign tail behind the Q2 down bank). Only the
    // scalar raw route {0, 7, 12, 15} binds; every other stage fails closed. 0: stock T3 route.
    uint32_t q2 = 0;
};
bool pack_fitq_ep3(unsigned stage, const FitqRoute&, uint32_t first, uint32_t total,
                   vmling::Dispatch*, std::string* why);
bool pack_fitq_route(unsigned stage, const FitqRoute&, vmling::Dispatch*, std::string* why);
// Opt-in VJ_DS41_MOE_EP3=1 Hybrid TP3-Attention / EP3-MoE BAR0 all-to-all dispatch.
bool moe_ep3_on();
bool pack_ep3_alltoall(const char* symbol, const void* args, uint64_t args_bytes,
                       uint64_t rx_capacity_bytes, vmling::Dispatch* out, std::string* why);
struct alignas(8) FitqGemvArgs {
    uint64_t codes, s_row, xq, out;
    uint32_t rows, k;
    float step, unit;
    int32_t suma;
    uint32_t reserved;
};
struct alignas(8) FitqFwhtArgs {
    uint64_t x, xq, xs;
    uint32_t blocks, reserved;
};
static_assert(sizeof(FitqGemvArgs) == 56 && offsetof(FitqGemvArgs, suma) == 48);
static_assert(sizeof(FitqFwhtArgs) == 32 && offsetof(FitqFwhtArgs, blocks) == 24);
bool pack_fitq_gemv(uint32_t format, const FitqGemvArgs&, uint64_t image_bytes, vmling::Dispatch*, std::string* why);
bool pack_fitq_fwht(const FitqFwhtArgs&, vmling::Dispatch*, std::string* why);

inline constexpr const char* kTagHcSplit = "hc_split";
inline constexpr const char* kTagHcPre = "hc_pre";
inline constexpr const char* kTagHcPost = "hc_post";
// Fused mHC (VJ_DS41_HC_FUSED=1): one launch for HcNorm + mixes + Sinkhorn + hc_pre + RMSNorm + quant image, and one
// launch for the BAR0 AllReduce + hc_post (ops/kernels/vj_ds41_hc_pre_fused.hip / vj_ds41_hc_post_ar_fused.hip).
inline constexpr const char* kTagHcPreFused = "hc_pre_fused";
inline constexpr const char* kTagHcPostArFused = "hc_post_ar_fused";
// VJ_DS41_FUSE_BOUNDARY=1: one launch for the Attn wo_b BAR0 AllReduce + Attn hc_post + the following FFN hc_pre
// (mix + Sinkhorn + collapse + RMSNorm + quant image): ops/kernels/vj_ds41_hc_boundary_fused.hip.
inline constexpr const char* kTagHcBoundaryFused = "hc_boundary_fused";
// VJ_DS41_HC_MEGA_V2=1 (opt-in, default OFF): tile-resident boundary schedule object (same HcBoundaryArgs ABI).
inline constexpr const char* kHcMegaV2Symbol = "vj_ds41_hc_boundary_mega_v2";
inline constexpr const char* kHcMegaV2Object = "vj_ds41_hc_boundary_mega_v2.hsaco";
// VJ_DS41_FUSE_ATTN_BOUNDARY=1: one launch for the FFN->Attn boundary: k7_down BAR0 AllReduce (or the generic FFN
// hc_post_ar_fused partial) + FFN hc_post + the next layer's Attn hc_pre + RMSNorm + Q8 image. The k7 path is
// ops/kernels/vj_ds41_hc_attn_boundary_fused.hip; the non-k7 path reuses vj_ds41_hc_boundary_fused with Q8 flags.
inline constexpr const char* kTagHcAttnBoundaryFused = "hc_attn_boundary_fused";
// VjDs41HcPreArgs.flags bits (vj_ds41_hc_pre_fused.hip)
inline constexpr uint32_t kHcPreOutF32 = 1u << 0, kHcPreOutBf16 = 1u << 1, kHcPreOutQ8 = 1u << 2,
                          kHcPreOutQ8_1 = 1u << 3, kHcPreSkipMixes = 1u << 4;
inline constexpr uint32_t kHcPreMaxDim = 5120u, kHcPostMaxTiles = 40u, kHcPostMaxRanks = 3u;
inline constexpr const char* kTagBf16 = "f32_to_bf16";
inline constexpr const char* kTagEngram = "engram";
inline constexpr const char* kTagRouter = "router";
inline constexpr const char* kTagWoA = "wo_a";
inline constexpr const char* kTagEngramGather = "engram_kv_gather";
inline constexpr const char* kTagTrunkGemv = "trunk_gemv";  // vj_ds41_trunk_gemv_b (VJ_DS41_TRUNK_GEMV=1)
inline constexpr const char* kTagTrunkGemvDual = "trunk_gemv_dual";  // fused wq_a + wkv dual-output Q8/W4A8 trunk GEMV (VJ_DS41_FUSE_QKV=1)
inline constexpr const char* kTagHead = "head";            // vj_ds41_head (VJ_DS41_FAST_HEAD=1)
inline constexpr const char* kTagHeadScreen = "head_q2_screen";  // vj_ds41_head_q2_screen (VJ_DS41_HEAD_Q2_SCREEN=1)
inline constexpr const char* kTagRmsQuant = "rms_quant";    // vj_ds41_rms_quant (VJ_DS41_RMS_QUANT=1)
inline constexpr const char* kTagDualQkvRms = "dual_qkv_rms";  // dual GEMV + independent Q/KV RMS epilogues
inline constexpr const char* kDualQkvRmsObject = "vj_ds41_dual_qkv_rms.hsaco";
const char* dual_qkv_rms_object_if_enabled();  // null before any path lookup or file access
const char* dual_qkv_rms_v2_object_if_enabled();  // VJ_DS41_FUSE_DUAL_RMS_V2=1 object
const char* raw_router_v2_object_if_enabled();
const char* trunk_b_v2_object_if_enabled();
// Shared by the real loader and offline probe tests. A disabled object never
// reaches the callback, even for an existence check.
template <class Load>
bool load_raw_m1_v2_objects(Load load) {
    for (const char* object : {raw_router_v2_object_if_enabled(), trunk_b_v2_object_if_enabled()})
        if (object && !load(object)) return false;
    return true;
}
inline constexpr const char* kTagRmsQuantPair = "rms_quant_pair";  // vj_ds41_rms_quant_pair, 2-WG fused q_a + kv norms
inline constexpr const char* kTagQuantF32 = "quant_f32";    // vj_ds41_quant_aux pure Sub4/Q8 quant (WOA_TP3 trunk)
inline constexpr const char* kTagRingWrite = "ring_write";
inline constexpr const char* kTagRingFuse = "ring_fuse";   // VJ_DS41_RING_FUSE=1: fp32 row -> bf16-round -> ring (vj_ds41_ring_fuse)
inline constexpr const char* kTagIdxBuild = "idx_build";
inline constexpr const char* kTagKvGather = "kv_gather";
inline constexpr const char* kTagCandSelect = "cand_select";
inline constexpr const char* kTagCandApply = "cand_apply";
// Opus MLA_VK_SEAM_SPEC s3 (vj_ds41_csa.hsaco core ops + vj_ds41_csa_attn.hsaco)
inline constexpr const char* kTagCsaRope = "csa_rope";        // rope_tail on a [rows][dim] fp32 value at a per-token position
inline constexpr const char* kTagCsaRopeFused = "csa_rope_fused";  // VJ_DS41_ROPE_FUSE=1: 1 launch batches up to kRopeMultiMax rope_tail tasks
inline constexpr const char* kTagAttnChain = "attn_chain";
inline constexpr const char* kTagCsaRopeRingFused = "csa_rope_ring_fused";  // VJ_DS41_FUSE_ROPE_RING=1: batched rope_tail + ring_fuse in one launch
inline constexpr const char* kTagCsaFp4 = "csa_fp4";          // fp4_row mode 0 (E8M0-32 fp32) / mode 1 (E4M3-16 288 B row)
inline constexpr const char* kTagCsaPool = "csa_pool";        // ratio-1 norm / ratio-r softmax pool
inline constexpr const char* kTagCsaScore = "csa_score";      // idx_score over ikey[0 .. n)
inline constexpr const char* kTagCsaSelect = "csa_select";    // idx_select (top-512 ascending, -1 padded; cand-mask build / use)
// VJ_DS41_RAW_IDX_FUSE=1 (opt-in, default OFF): fused raw M=1 idx_score + idx_select_fast
inline constexpr const char* kTagCsaScoreSelect = "csa_score_select";  // vj_ds41_raw_idx_score_select
// VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 (opt-in, default OFF): fused raw M=1 non-core tail.
inline constexpr const char* kTagCsaIndexFront = "csa_index_front";  // vj_ds41_idx_front_fused (attn_q_b + proj [+ comp_kv + comp_gate])
inline constexpr const char* kTagCsaIndexTail = "csa_index_tail";    // vj_ds41_idx_tail_fused (pool/quant/attn_k/k_norm/rope/fp4 + fp4/score/select)
inline constexpr const char* kTailFusedObject = "vj_ds41_tail_fused.hsaco";
inline constexpr const char* kTagCsaAttn = "csa_attn";        // MlaLatentArgs, one group per head
// Opus Spec 1 unified k=7 MoE (ops/kernels/vj_ds41_k7_moe.hip, object vj_ds41_k7_moe.hsaco, VJ_DS41_K7_MOE=1): two dispatches per layer.
inline constexpr const char* kTagK7Quant = "k7_quant";  // fr (fp32) -> Q8 codes + f32 scale + i32 block sum (what k7_gu reads)
inline constexpr const char* kTagRouterGemv = "router_gemv";  // fc + ffn_norm -> fr + lg (one launch, VJ_DS41_ROUTER_GEMV=1)
inline constexpr const char* kTagRouterLogits = "router_logits";  // raw fr -> lg GemvF32 (VJ_DS41_ZERO_VM_BLOCKS=1)
inline constexpr const char* kTagRouterLogitsR3K6 = "router_logits_r3k6";  // fr -> lg -> ids/wt (Sol R3/K6)
inline constexpr const char* kTagRouterOnepass = "router_onepass";
inline constexpr const char* kTagRouterSuper = "router_super";
inline constexpr const char* kTagRouterLogits136Ultra = "router_logits_136_ultra";  // 136-e top6 fused ultra (VJ_DS41_ROUTER_136_ULTRA=1)
inline bool is_fused_router_logits_tag(const std::string& tag) {
    return tag == kTagRouterLogitsR3K6 || tag == kTagRouterLogits136Ultra ||
           tag == kTagRouterOnepass || tag == kTagRouterSuper;
}

inline constexpr const char* kTagRouterFused = "router_fused";  // single-pass norm + GEMV + Top-K (VJ_DS41_ROUTER_FUSED=1)
inline constexpr const char* kTagK7Gu = "k7_gu";
inline constexpr const char* kTagK7Q2 = "k7_q2";  // hybrid routed Q2 gate/up + shared W4 (VJ_DS41_HYBRID_Q2_LAYERS)
inline constexpr const char* kTagK7Down = "k7_down";
// Deterministic 7-WG Split-KV sparse MLA (ops/kernels/vj_mla_splitkv.hip, VJ_DS41_CSA_SPLITKV=1): SplitArgs -> SplitDesc.
inline constexpr const char* kTagCsaSplitKV = "csa_splitkv";
inline constexpr uint32_t kNoPos = 0xffffffffu;

// wo_a / ring-write flag bits (vj_mla_olora_sliding_delta.hip)
inline constexpr uint32_t kFlagQuantAct = 1u, kFlagOutF32 = 2u;
inline constexpr uint32_t kFmtBf16 = 0, kFmtFp8E4m3 = 1, kFmtFp4E2m1 = 2;

// Router object for a layer: R = ceil(n_experts / 64) in 1..6, K in {3, 6}. False (with `why`) when no variant is built.
struct RouterVariant { uint32_t r = 0, k = 0; std::string symbol, object; };
bool select_router_variant(uint32_t n_experts, uint32_t top_k, RouterVariant* out, std::string* why);
// Smallest wo_a token tile (1, 2, 4, 8) that covers m tokens in one workgroup column; 0 when m > 8.
uint32_t olora_tile(uint32_t m);

struct HcSplitIn { uint64_t mixes = 0, scale = 0, base = 0, pre = 0, post = 0, comb = 0; uint64_t mixes_bytes = 0;
                   uint32_t n = 1, hc = 4, iters = 20; float eps = 1e-6f; };
bool pack_hc_split(const HcSplitIn& in, vmling::Dispatch* out, std::string* why);
struct HcPreIn { uint64_t x = 0, pre = 0, y = 0; uint64_t x_bytes = 0, y_bytes = 0; uint32_t n = 1, dim = 0, hc = 4; };
bool pack_hc_pre(const HcPreIn& in, vmling::Dispatch* out, std::string* why);
struct HcPostIn { uint64_t f = 0, res = 0, post = 0, comb = 0, y = 0; uint64_t f_bytes = 0, res_bytes = 0, y_bytes = 0;
                  uint32_t n = 1, dim = 0, hc = 4; };
bool pack_hc_post(const HcPostIn& in, vmling::Dispatch* out, std::string* why);
// Fused pre: x [n][4][dim] fp32 + hc_fn [24][4*dim] + hc_scale [3] + hc_base [24] + pre_in [n][4] + norm_w [dim] ->
// pre/post/comb [n][4]/[n][4]/[n][16] + the normalized activation image selected by flags (fp32 / bf16 / Q8 / Q8_1).
struct HcPreFusedIn {
    uint64_t x = 0, hc_fn = 0, hc_scale = 0, hc_base = 0, pre_in = 0, norm_w = 0;
    uint64_t pre = 0, post = 0, comb = 0, y = 0, ybf16 = 0, yq8 = 0, yq8s = 0, yq1 = 0, status = 0;
    uint64_t scratch = 0;  // VJ_DS41_HC_PRE_FAST=1 decode path scratch (kHcPreFastScratchBytes, zero-init, self-reset)
    uint64_t x_bytes = 0, pre_in_bytes = 0, pre_bytes = 0, post_bytes = 0, comb_bytes = 0;
    uint64_t y_bytes = 0, ybf16_bytes = 0, yq8_bytes = 0, yq8s_bytes = 0, yq1_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint32_t n = 1, dim = 0, iters = 20, flags = 0;
    float hc_eps = 1e-6f, norm_eps = 1e-20f;
    bool force_legacy_fused = false;  // Ultra DSpark draft_batch expects the 144 B vj_ds41_hc_pre_fused ABI
};
inline constexpr uint64_t kHcPreFastScratchBytes = 24576ull;
inline constexpr uint32_t kHcPreFastBlocks = 193u;  // 192 mix-chunk WGs + 1 collapse/RMS/quant WG
// VJ_DS41_HC_PRE_FAST=1 (opt-in, default 0): decode fast path for hc_pre_fused.
bool hc_pre_fast_on();
// VJ_DS41_HC_PRE_V2=1 (opt-in, default OFF): 24 mix-row WGs + 20 parallel collapse/RMS/quant WGs.
inline constexpr const char* kHcPreV2Symbol = "vj_ds41_hc_pre_v2";
inline constexpr const char* kHcPreV2Object = "vj_ds41_hc_pre_v2.hsaco";
inline constexpr uint32_t kHcPreV2Blocks = 44u;
bool hc_pre_v2_on();
bool hc_pre_v2_object_enabled(const char* object);
bool pack_hc_pre_fused(const HcPreFusedIn& in, vmling::Dispatch* out, std::string* why);
// Fused TP<=3 BAR0 AllReduce + hc_post: reduces `partial` (fp32 or fp16 image) across ranks and applies
// y[k] = post[k] * f + sum_j comb[j][k] * res[j] in place over `res` (or into `dst` when non-zero).
struct HcPostArFusedIn {
    uint64_t partial = 0, rx = 0, peer_rx[kHcPostMaxRanks] = {}, flag = 0, peer_flag[kHcPostMaxRanks] = {};
    uint64_t counters = 0, post = 0, comb = 0, res = 0, dst = 0, out = 0, status = 0;
    uint64_t partial_bytes = 0, post_bytes = 0, comb_bytes = 0, res_bytes = 0, dst_bytes = 0, out_bytes = 0;
    uint32_t n = 1, dim = 0, tile_rows = 256, splits = 1, me = 0, nranks = 3, wire = 0, flags = 0, epoch = 1;
};
bool pack_hc_post_ar_fused(const HcPostArFusedIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why);
// Fused Attn->FFN boundary: TP<=3 BAR0 AllReduce of `partial` + Attn hc_post over the residual `hc` [4][dim] fp32
// in place + FFN hc_pre (HcNorm + 24-mix GEMV + Sinkhorn + collapse with `pre_in` + RMSNorm with optional `norm_w`)
// producing pre_out/post_out/comb_out and the activation image selected by flags (same bit values as HcPreFusedIn).
struct HcBoundaryIn {
    uint64_t partial = 0, rx = 0, peer_rx[kHcPostMaxRanks] = {}, flag = 0, peer_flag[kHcPostMaxRanks] = {};
    uint64_t ar_post = 0, ar_comb = 0, hc = 0;
    uint64_t hc_fn = 0, hc_scale = 0, hc_base = 0, pre_in = 0, norm_w = 0;
    uint64_t pre_out = 0, post_out = 0, comb_out = 0;
    uint64_t y = 0, ybf16 = 0, yq8 = 0, yq8s = 0, yq1 = 0;
    uint64_t scratch = 0, status = 0;
    uint64_t scratch_bytes = 0; // required for the mega schedule's extra partials
    bool mega = false;
    bool boundary_v3 = false;  // VJ_DS41_HC_BOUNDARY_V3=1 staged collapse
    uint64_t raw_projections = 0;  // immutable 64 B trunk + 64 B Super descriptor
    bool mega_v2 = false;       // VJ_DS41_HC_MEGA_V2=1 tile-resident schedule (kV2ScratchBytes)
    uint64_t partial_bytes = 0, ar_post_bytes = 0, ar_comb_bytes = 0, hc_bytes = 0;
    uint64_t pre_in_bytes = 0, pre_out_bytes = 0, post_out_bytes = 0, comb_out_bytes = 0;
    uint64_t y_bytes = 0, ybf16_bytes = 0, yq8_bytes = 0, yq8s_bytes = 0, yq1_bytes = 0;
    uint32_t dim = 0, tile_rows = 256, me = 0, nranks = 3, wire = 0, flags = 0, epoch = 1, iters = 20;
    float hc_eps = 1e-6f, norm_eps = 1e-20f;
};
bool pack_hc_boundary_fused(const HcBoundaryIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why);
// VJ_DS41_HC_MEGA_V2=1 (opt-in, default OFF): true only when the env toggle is truthy; the v2 object is
// filtered out of the device loader whenever this is false so default runs never map it.
bool hc_mega_v2_on();
bool hc_mega_v2_object_enabled(const char* object);
// VJ_DS41_VERIFY_MOE_V2=1 (opt-in, default OFF): weight-once M<=4 down + owner-only activation GU
// verify twins. The two v2 objects are filtered out of the device loader unless the env toggle is on.
inline constexpr const char* kVerifyM4V2Object = "vj_ds41_verify_m4_v2.hsaco";
inline constexpr const char* kVerifyM6V2Object = "vj_ds41_verify_m6_v2.hsaco";
bool verify_moe_v2_on();
bool verify_moe_v2_object_enabled(const char* object);
bool verify_pmc_kill_on();
// VJ_DS41_VERIFY_LEAN_M2=1 (opt-in, default 0): dedicated MaxM=2 pmc_gu2/pmc_down2/dense_v5_m2 verify objects.
bool verify_lean_m2_on();
bool verify_sol_v2_on();
bool verify_v5_sources_on();
// VJ_DS41_VERIFY_DENSE_V6 (default ON under SOL v2, =0 reverts to v5): barrier-once
// M 5..6 W4A8/W4A4 trunk GEMV (vj_ds41_verify_dense_v6.hsaco). Shapes outside
// vjdv6::supported() keep the v5 kernel.
bool verify_dense_v6_on();
// VJ_DS41_VERIFY_WOA_V4 (default ON on the v3 wo_a paths, =0 keeps v3): bit-identical LDS-staged M 2..6
// wo_a compute kernel vj_woa_w4_verify_v4 (vj_ds41_verify_woa_v4.hsaco), same WoAArgs and prep packet.
bool verify_woa_v4_on();
enum class VerifyDense : uint8_t { Off, V2, V3, V4 };
VerifyDense verify_dense_from_env();
const char* verify_dense_object(VerifyDense variant);
bool verify_gu_woa_v3_on();
// VJ_DS41_VERIFY_WOA_CSA_V2=1 (opt-in, default OFF): weight-once 2D-tiled wo_a
// and shared-KV M-token verify CSA attention (V2 objects only loaded when armed).
bool verify_woa_csa_v2_on();
bool verify_gu_v4_on();
// V5 takes precedence over V4 and independently reuses the V3 prep. Nulls
// are never probed; V5 does not implicitly opt in to WoA V3.
bool verify_gu_v5_on();
bool verify_gu_v6_on();
bool verify_gu_compact_on();
bool q2_moe_on();
bool q2_down_on();
std::array<const char*, 4> verify_gu_objects();
// V4 takes precedence over V3; either selects the same split down/AR ABI.
// The ordered loader list includes the shared AR object at most once.
bool verify_down_v3_on();
bool verify_down_v4_on();
inline bool verify_down_split_on() { return verify_sol_v2_on() || verify_down_v4_on() || verify_down_v3_on(); }
enum class VerifyAr { V1, V2, V3, V4, V5 };
struct VerifyArVariant {
    VerifyAr version;
    const char* symbol;
    const char* object;
    uint32_t tiles, threads;
};
VerifyArVariant verify_ar_from_env();
const char* verify_ar_symbol();
bool verify_head_batch_on();
bool pack_verify_head_batch(const vjds41spec::HeadArgs& head, uint64_t activation, uint32_t m,
                            uint32_t out_stride, uint32_t compute_units,
                            vmling::Dispatch* prep, vmling::Dispatch* project);
std::array<const char*, 5> verify_split_objects(bool ar_post_split);
// Fused FFN->Attn boundary: two launch shapes behind one plan tag.
//   * k7 == true: K7AttnBoundaryArgs (256 B) = vj_ds41_k7_down (down + combine + FP16-wire BAR0 AllReduce -> fo)
//     + FFN hc_post in place over `hc` [4][dim] + next-layer Attn hc_pre (hc_fn [24][4*dim] + hc_scale [3] +
//     hc_base [24] + carried `pre_in` [4] + optional `norm_w` [dim] gamma) -> pre/post/comb + Q8 (`yq8`,`yq8s`).
//     The six BAR0 peer pointers live in a static 48 B `peer_tbl` = [rx0,rx1,rx2,flag0,flag1,flag2].
//   * k7 == false: the generic HcBoundaryArgs path (same fields as HcBoundaryIn) with Q8 output, launched as
//     vj_ds41_hc_boundary_fused on the FFN partial `partial` (fo) + fpost/fcomb + next Attn hc_pre.
struct HcAttnBoundaryIn {
    bool k7 = false;
    // Generic HcBoundaryArgs path (partial = fo from the FFN residual add; yq8/yq8s Q8 output only).
    uint64_t partial = 0, rx = 0, peer_rx[kHcPostMaxRanks] = {}, flag = 0, peer_flag[kHcPostMaxRanks] = {};
    uint64_t ar_post = 0, ar_comb = 0, hc = 0;
    uint64_t hc_fn = 0, hc_scale = 0, hc_base = 0, pre_in = 0, norm_w = 0;
    uint64_t pre_out = 0, post_out = 0, comb_out = 0;
    uint64_t yq8 = 0, yq8s = 0, scratch = 0, status = 0;
    uint64_t partial_bytes = 0, ar_post_bytes = 0, ar_comb_bytes = 0, hc_bytes = 0;
    uint64_t pre_in_bytes = 0, pre_out_bytes = 0, post_out_bytes = 0, comb_out_bytes = 0;
    uint64_t yq8_bytes = 0, yq8s_bytes = 0;
    // k7 path: raw k7_down inputs (eaq/eas/easum from k7_gu, idx/w from the router) and the static peer table.
    uint64_t down_img = 0, expert_stride = 0, sh_down_img = 0;
    uint64_t eaq = 0, eas = 0, easum = 0, idx = 0, w = 0;
    uint64_t peer_tbl = 0;
    uint64_t eaq_bytes = 0, eas_bytes = 0, easum_bytes = 0;
    uint32_t inter = 0, q3_stride = 0, w4_stride = 0, experts = 0;
    uint32_t dim = 0, tile_rows = 88, me = 0, nranks = 3, flags = 0, epoch = 1, iters = 20;
    float hc_eps = 1e-6f, norm_eps = 1e-20f;
};
bool pack_hc_attn_boundary_fused(const HcAttnBoundaryIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why);
struct Bf16In { uint64_t x = 0, y = 0; uint64_t x_bytes = 0, y_bytes = 0; uint32_t n = 0; };
bool pack_bf16(const Bf16In& in, vmling::Dispatch* out, std::string* why);

// Engram residual injection (vj_ds41_engram.hsaco): hc [n][4][dim] updated in place from the wkv row
// ekv [n][5][dim] (4 key streams then value) against the pre-multiplied qk [4][dim] fp32 weight image.
struct EngramIn {
    uint64_t hc = 0, ekv = 0, qk = 0;
    uint64_t hc_bytes = 0, ekv_bytes = 0, qk_bytes = 0;
    uint32_t n_tokens = 1, dim = 0, hc_mult = 4;
    float eps = 1e-20f;
};
bool pack_engram(const EngramIn& in, vmling::Dispatch* out, std::string* why);

struct EngramGatherIn {
    uint64_t local = 0, out = 0, status = 0;
    uint64_t local_bytes = 0, out_bytes = 0, rx_bytes = 0;
    uint64_t peer_rx[3] = {}, peer_flag[3] = {};
    uint32_t full_rows = 0, tp = 0, rank = 0, epoch = 0;
};
bool pack_engram_gather(const EngramGatherIn& in, vmling::Dispatch* out, uint32_t* epoch_off, std::string* why);

struct RouterIn {
    uint64_t logits = 0, bias = 0, ids = 0, weights = 0, k_eff = 0;
    uint64_t logits_bytes = 0, ids_bytes = 0, weights_bytes = 0;
    uint32_t n_tokens = 1, n_experts = 0, top_k = 0, slot_stride = 0;
    float gate_temp = 1.0f, route_scale = 1.0f, top_p = 0.0f;  // top_p <= 0: nucleus tail-skip off
    uint32_t min_k = 1, renorm_after_top_p = 0;
    // VEGAJET_DS41_MAX_EXPERTS: 0 (or >= top_k) = full top_k; 1..top_k caps routed experts and pads tail slots
    // id=-1 / weight=0 through the logical top_k; the row stride is unchanged.
    uint32_t max_experts = 0;
    // Wave64 DPP bitonic router (ops/kernels/vj_ds41_router_dpp.hip, VJ_DS41_ROUTER_DPP=1): one 64-thread work-group per token,
    // 384 experts / top-6, 128 experts / top-3, or (VJ_DS41_ROUTER_DPP_136=1) 136 experts / top-6, no nucleus tail-skip
    // (top_p must be <= 0) and no k_eff word.
    bool dpp = false;
    bool raw_v2 = false;  // eligible scalar router site; the packer also checks the opt-in and bound images
    uint64_t bias_bytes = 0;
};
// True when the DPP router is built for this shape (384 / 6 or 128 / 3; 136 / 6 with VJ_DS41_ROUTER_DPP_136=1).
bool router_dpp_supported(uint32_t n_experts, uint32_t top_k);
// Shared with batched prefill when it patches n_tokens on the same dispatch.
uint32_t router_workgroups(const std::string& symbol, uint32_t n_tokens);
bool pack_router(const RouterIn& in, vmling::Dispatch* out, std::string* why);

// wo_a: o [m, groups * dg] bf16 (o_stride elements per token) x wo_a [groups, R, dg] bf16 -> out [m, groups * R] f32
struct WoAIn {
    uint64_t o = 0, wo_a = 0, out = 0;
    uint64_t o_bytes = 0, wo_a_bytes = 0, out_bytes = 0;
    uint32_t m = 1, groups = 0, R = 0, dg = 0, o_stride = 0, out_stride = 0, flags = kFlagQuantAct | kFlagOutF32;
    // fp8: wo_a is the native image E4M3 [groups * R][dg] codes ++ UE8M0 [ceil(groups * R / 32)][dg / 32] scales (vj_mla_olora_fp8_mt*)
    bool fp8 = false;
    // w4 (VJ_DS41_WOA_W4=1): wo_a is the native two-plane VJ_Q4_DOT8 image (signed nibble words then FP16 group-32
    // scales) and runs olora_wo_a_w4_kernel in vj_mla_olora_w4.hsaco. Takes precedence over fp8.
    bool w4 = false;
    bool raw_650 = false;
};
// Bytes of the native FP8 wo_a image (32 x 32 scale blocks).
inline uint64_t woa_fp8_image_bytes(uint64_t groups, uint64_t R, uint64_t dg) {
    return groups * R * dg + ((groups * R + 31) / 32) * ((dg + 31) / 32);
}
// Bytes of the two-plane VJ_Q4_DOT8 wo_a image: nibble words [groups * R][dg / 2] then FP16 scales [groups * R][dg / 32].
inline uint64_t woa_w4_image_bytes(uint64_t groups, uint64_t R, uint64_t dg) {
    const uint64_t rows = groups * R;
    return rows * (dg / 2) + rows * (dg / 32) * 2;
}
bool pack_wo_a(const WoAIn& in, vmling::Dispatch* out, std::string* why);

// Trunk GEMV design B (vj_ds41_trunk_gemv_b.hsaco, ops/kernels/vj_ds41_trunk_gemv_b.hip): y[rows] = W[rows][cols] x.
// fmt 0 = W4A4 (VJ_Q4_DOT8 weights, packed int4 x + float2{scale, sum}), 1 = Q8 (VJ_Q8_DP4A, int8 x + float scale),
// 2 = W4A8 (VJ_Q4_DOT8 weights, int8 x + float scale).
inline constexpr uint32_t kTrunkW4A4 = 0, kTrunkQ8 = 1, kTrunkW4A8 = 2;
// TrunkGemvBArgs.flags bit: x is the raw fp32 [cols] image and the kernel quantises it in its LDS prologue
// (VJ_DS41_FUSE_WO_Q=1 eliminates the standalone vj_ds41_quant_aux launch); xs is unused.
inline constexpr uint32_t kTrunkFuseQ = 1u;

// Dual Split-K for narrow trunk GEMV projections (vj_ds41_trunk_gemv_sk in the same hsaco): an output tile is
// 8 rows (one 256-thread WG). When ceil(rows/8) < 240 the planner splits the K dimension into 32-block chunk
// iterations (32 blocks = 1024 columns per iteration, <= 8 for cols <= 8192) and fills up to the next power-of-two
// split that reaches 240 WGs (e.g. wq_a 1280x5120 -> 2x160=320, wkv 512x5120 -> 4x64=256). Every split writes the
// deterministic chunk scalar partials[chunk][row] (fixed 32-lane butterfly per chunk) and the last arrival sums
// chunk partials in ascending chunk order, which is bit-exact with split_k == 1.
inline constexpr uint32_t kTrunkSplitTargetWgs = 240u;
inline constexpr uint32_t kTrunkSplitMax = 8u;
inline constexpr uint32_t kTrunkSplitMaxRows = 239u * 8u;  // ceil(rows/8) < 240
inline constexpr uint64_t kTrunkSplitPartialsStride = 239ull * 8ull * 8ull * 4ull;  // max rows * 8 chunks * f32 (61184 B)
inline constexpr uint64_t kTrunkSplitCountersBytes = 1024ull;  // >= 239 tiles * u32 (aligned)
inline constexpr uint64_t kTrunkSplitScratchBytes = 65536ull;
struct TrunkSplitKPlan {
    uint32_t row_wgs = 0, split_k = 1, total_wgs = 0, chunks = 0;
    bool engaged = false;
};
inline uint32_t trunk_split_chunks(uint32_t cols) {
    return cols && !(cols & 31u) ? ((cols >> 5) + 31u) / 32u : 0u;
}
inline TrunkSplitKPlan plan_trunk_splitk(uint32_t rows, uint32_t cols) {
    TrunkSplitKPlan p;
    if (!rows || !cols || (cols & 31u) || cols > 8192u) return p;
    p.chunks = trunk_split_chunks(cols);
    p.row_wgs = (rows + 7u) / 8u;
    if (p.row_wgs < kTrunkSplitTargetWgs && p.chunks >= 2u) {
        uint32_t s = 1u;
        for (uint32_t cand = 2u; cand <= kTrunkSplitMax && cand <= p.chunks; cand <<= 1) {
            s = cand;
            if (p.row_wgs * s >= kTrunkSplitTargetWgs) break;
        }
        p.split_k = s;
        p.engaged = s > 1u;
    }
    p.total_wgs = p.row_wgs * p.split_k;
    return p;
}

struct TrunkGemvIn {
    uint64_t w = 0, ws = 0, x = 0, xs = 0, y = 0;
    uint64_t x_bytes = 0, xs_bytes = 0, y_bytes = 0;
    uint32_t rows = 0, cols = 0, fmt = kTrunkW4A4;
    bool fuse_q = false, ultra = false;
    uint32_t grid_rows = 0; // optional uniform TP row bound; bypasses Split-K
    // Dual Split-K scratch (must be bound when the planner engages or split_k > 1): [chunks][rows] fp32 partials and
    // [ceil(rows/8)] u32 arrival counters (zero-initialised, self-reset by the kernel). split_k 0 = planner auto,
    // 1 = force the non-split kernel, >1 = explicit split.
    uint64_t partials = 0, counters = 0, partials_bytes = 0, counters_bytes = 0;
    uint32_t split_k = 0;
    bool raw_v2 = false;  // scalar attention wq_b/wo_b site
    bool raw_650 = false;
};
bool trunk_b_v2_eligible(const TrunkGemvIn& in);
bool pack_trunk_gemv(const TrunkGemvIn& in, vmling::Dispatch* out, std::string* why);

// Fused dual-output trunk GEMV (vj_ds41_trunk_gemv_dual, same vj_ds41_trunk_gemv_b.hsaco object): wq_a + wkv
// read one shared int8 activation row + scales. 96 B TrunkGemvDualArgs, grid = (grid_a + grid_b) WGs of 256;
// WGs 0..grid_a-1 write y_a[rows_a], WGs grid_a..grid_a+grid_b-1 write y_b[rows_b]. Both sides are kTrunkQ8
// (VJ_Q8_DP4A weight planes) or both kW4A8 (VJ_Q4_DOT8 weight planes, VJ_DS41_QKV_W4=1 / VJ_DS41_TRUNK_ALL_W4=1).
struct TrunkGemvDualIn {
    uint64_t w_a = 0, ws_a = 0, w_b = 0, ws_b = 0, x = 0, xs = 0, y_a = 0, y_b = 0;
    uint64_t x_bytes = 0, xs_bytes = 0, y_a_bytes = 0, y_b_bytes = 0;
    uint32_t rows_a = 0, rows_b = 0, cols = 0, fmt = kTrunkQ8;
    bool ultra = false;
};
bool pack_trunk_gemv_dual(const TrunkGemvDualIn& in, vmling::Dispatch* out, std::string* why);

// Fast straight DS41 LM head (ops/kernels/vj_ds41_head.hip, VJ_DS41_FAST_HEAD=1): RmsF32(output_norm) -> Q8_1 in LDS ->
// VJ_Q4_DOT8 output.weight GEMV -> local argmax -> 8-byte BAR0 tropical argmax across tp_n ranks.
// w/ws are this rank's VJ_Q4_DOT8 head shard planes; part is scratch of 8 * nwg bytes; epoch is patched per token.
struct HeadIn {
    uint64_t x = 0, gamma = 0, w = 0, ws = 0, part = 0, out_next = 0, status = 0, bar = 0;
    uint64_t peer_pair[4] = {}, peer_flag[4] = {};
    uint64_t x_bytes = 0, part_bytes = 0;
    // Opt-in FR-Spec dynamic shortlist (VJ_DS41_LMHEAD_SHORTLIST_FAST=1): optional u32 local row ids.
    uint64_t row_ids = 0;
    uint32_t rows = 0, row0 = 0, dim = 0, me = 0, tp_n = 1, epoch = 1, n_rows = 0, flags = 0;
    float eps = 1e-20f;
};
bool pack_head(const HeadIn& in, vmling::Dispatch* out, std::string* why);
// VJ_DS41_LMHEAD_SHORTLIST_FAST=1 (opt-in, default OFF): opt-in fused FR-Spec shortlist LM head family.
bool lmhead_shortlist_fast_on();
// VJ_DS41_DSPARK_HEAD_Q2=1: the 2-bit VJ_Q2_DOT8 draft head (ops/kernels/vj_ds41_head_q2.hip, same 160 B
// HeadArgs ABI; w/ws are the code plane and group-64 metadata plane instead of the W4 nibble/scale planes).
// dim must be a multiple of 64 (the Q2 group).
bool pack_head_q2(const HeadIn& in, vmling::Dispatch* out, std::string* why);
// VJ_DS41_HEAD_Q2_SCREEN=1 stage 1: sharded VJ_Q2_DOT8 screen over rows [row0, row0+rows) for M = 1..6
// positions, emitting the top-256 (logit, global_id) candidates per position. 208 B HeadQ2ScreenArgs.
struct HeadQ2ScreenIn {
    uint64_t x = 0, gamma = 0, w = 0, ws = 0, logits = 0, cand = 0, bar = 0, status = 0;
    uint64_t peer_cand[4] = {}, peer_rx[4] = {}, peer_flag[4] = {};
    uint64_t x_bytes = 0, logits_bytes = 0, cand_bytes = 0;
    uint32_t rows = 0, row0 = 0, dim = 0, me = 0, tp_n = 1, epoch = 1, M = 1;
    float eps = 1e-20f;
};
bool pack_head_q2_screen(const HeadQ2ScreenIn& in, vmling::Dispatch* out, std::string* why);
// VJ_DS41_HEAD_Q2_SCREEN=1 stage 2: exact VJ_Q4_DOT8/FP16 re-score of the 256 screen candidates per position
// plus the 8-byte BAR0 tropical argmax. 192 B HeadRescoreArgs, grid = 32 WGs x M positions.
struct HeadRescoreIn {
    uint64_t x = 0, gamma = 0, w = 0, ws = 0, cand = 0, out_pairs = 0, out_next = 0, status = 0, bar = 0, part = 0;
    uint64_t peer_pair[4] = {}, peer_flag[4] = {};
    uint64_t x_bytes = 0, cand_bytes = 0, part_bytes = 0, bar_bytes = 0;
    uint32_t rows = 0, row0 = 0, dim = 0, me = 0, tp_n = 1, epoch = 1, M = 1;
    float eps = 1e-20f;
};
bool pack_head_rescore(const HeadRescoreIn& in, vmling::Dispatch* out, std::string* why);

// DS41 tiny standalone RMSF32 + optional quantisation (vj_ds41_rms_quant.hsaco, ops/kernels/vj_ds41_rms_quant.hip).
// One 256-thread work-group (4 waves) owns one fp32 row (cols % 32 == 0, cols <= 8192):
//   mode 0 (kRmsSub4)  : fp32 out + packed signed int4 codes + float2{scale, scale * sum} per 32
//   mode 1 (kRmsQ8)    : optional fp32 out (0 = Q8-only attn_norm) + int8 codes + fp32 scale per 32
//   mode 2 (kRmsF32)   : fp32 out only.
inline constexpr uint32_t kRmsSub4 = 0, kRmsQ8 = 1, kRmsF32Only = 2;
struct RmsQuantIn {
    uint64_t x = 0, w = 0, out = 0, q = 0, sc = 0;
    uint64_t x_bytes = 0, out_bytes = 0, q_bytes = 0, sc_bytes = 0;
    uint32_t cols = 0, mode = kRmsSub4;
    float eps = 1e-20f;
};
bool pack_rms_quant(const RmsQuantIn& in, vmling::Dispatch* out, std::string* why);
// Same kernel object/ABI as pack_rms_quant, but the vj_ds41_quant_aux entry point (WOA_TP3 trunk helper).
bool pack_rms_quant_aux(const RmsQuantIn& in, vmling::Dispatch* out, std::string* why);
// Pure fp32 -> Sub4 packed int4 / Canonical Q8 activation quantisation (vj_ds41_quant_aux modes 3 / 4).
struct QuantF32In {
    uint64_t x = 0, q = 0, sc = 0;
    uint64_t x_bytes = 0, q_bytes = 0, sc_bytes = 0;
    uint32_t cols = 0;
    bool sub4 = false;
};
bool pack_quant_f32_aux(const QuantF32In& in, vmling::Dispatch* out, std::string* why);

// Fused 2-work-group pair (vj_ds41_rms_quant_pair, ops/kernels/vj_ds41_rms_quant.hip): blockIdx.x == 0 runs q
// (attn_q_a_norm, mode 0/1) and blockIdx.x == 1 runs kv (attn_kv_norm, mode 2) simultaneously on two CUs in one
// launch. Ring = 2 x 256 threads, 128 B RmsQuantPairArgs (the two 64 B RmsQuantArgs images back to back).
// VJ_DS41_RMS_PAIR_FAST=1 selects the 512-thread vectorised twin in vj_ds41_rms_quant_fast.hsaco (same 128 B ABI).
struct RmsQuantPairIn {
    RmsQuantIn q;    // 1280 cols, mode 0 (Sub4) or 1 (Q8_1)
    RmsQuantIn kv;   // 512 cols, mode 2 (fp32 out only)
};
bool pack_rms_quant_pair(const RmsQuantPairIn& in, vmling::Dispatch* out, std::string* why);
bool pack_dual_qkv_rms(const TrunkGemvDualIn& gemv, const RmsQuantPairIn& rms, uint64_t counters,
                      vmling::Dispatch* out, std::string* why, bool scalar_v2 = false);

struct RingWriteIn { uint64_t src = 0, dst = 0, src_bytes = 0, dst_bytes = 0; uint32_t m = 1, D = 0, start_pos = 0, ring_slots = 0, fmt = kFmtFp8E4m3; };
bool pack_ring_write(const RingWriteIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why);
// Fused f32_to_bf16 + window ring write (ops/kernels/vj_mla_olora_sliding_delta.hip, vj_ds41_ring_fuse, VJ_DS41_RING_FUSE=1):
// `src` is the fp32 [m][D] row image, `dst` the same ring / chunk buffer layout as pack_ring_write. Same 36 B kernarg.
struct RingFuseIn { uint64_t src = 0, dst = 0, src_bytes = 0, dst_bytes = 0; uint32_t m = 1, D = 0, start_pos = 0, ring_slots = 0, fmt = kFmtFp8E4m3; };
bool pack_ring_fuse(const RingFuseIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why);
struct IdxBuildIn { uint64_t out = 0, cmp_idx = 0; uint32_t m = 1, start_pos = 0, W = 0, cmp_w = 0, cmp_base = 0; };
bool pack_idx_build(const IdxBuildIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why);
struct KvGatherIn { uint64_t win = 0, cmp = 0, idx = 0, out = 0; uint32_t m = 1, topk = 0, D = 0, cmp_base = 0, win_fmt = kFmtFp8E4m3, cmp_fmt = kFmtFp4E2m1; };
bool pack_kv_gather(const KvGatherIn& in, vmling::Dispatch* out, std::string* why);

// lens == 0: every row uses `len` (decode); then *len_offset is the byte offset of that by-value field (patched per token).
struct CandSelectIn { uint64_t logits = 0, lens = 0, mask = 0; uint32_t rows = 1, width = 0, stride = 0, block_size = 8, topk_blocks = 2048, len = 0; };
bool pack_cand_select(const CandSelectIn& in, vmling::Dispatch* out, uint32_t* len_offset, std::string* why);
struct CandApplyIn { uint64_t logits = 0, mask = 0; uint32_t rows = 1, width = 0, stride = 0; };
bool pack_cand_apply(const CandApplyIn& in, vmling::Dispatch* out, std::string* why);

// ---- CSA core ops (ops/kernels/vj_ds41_csa.hip, object vj_ds41_csa.hsaco). Per-token fields are reported by byte offset:
// `pos_offset` (u32 position field), `n_offset` (u32 visible-row count field), `dst_offset` (u64 destination pointer that
// advances by one row per completed group). The engine patches them before each token (core/vm_engine.hpp Ds41PosPatch).
struct RopeTailIn { uint64_t x = 0, table = 0, x_bytes = 0; uint32_t rows = 0, dim = 0, pos = 0; int32_t sign = 1; };
bool pack_rope_tail(const RopeTailIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why);
// VJ_DS41_ROPE_FUSE=1: one launch carries up to kRopeMultiMax independent rope_tail tasks. pos_offsets receives the
// byte offset of each task's u32 position field inside the by-value RopeMultiArgs image (patched per token).
struct RopeMultiIn {
    RopeTailIn t[vjds41spec::kRopeMultiMax];
    uint32_t n = 0;
};
bool pack_rope_tail_multi(const RopeMultiIn& in, vmling::Dispatch* out, uint32_t* pos_offsets, std::string* why);
// VJ_DS41_FUSE_ROPE_RING=1: one launch runs up to kRopeMultiMax rope_tail tasks and also quantises/stores the
// fp32 [m][D] image of task `ring_task` into the ring / chunk destination (bytes identical to rope_tail_multi
// followed by ring_fuse). pos_offsets receives the task position offsets; ring_pos_offset the start_pos word.
struct RopeRingFusedIn {
    RopeMultiIn rope;
    uint64_t ring_dst = 0, ring_dst_bytes = 0;
    uint32_t ring_task = 0, m = 1, D = 0, start_pos = 0, ring_slots = 0, fmt = kFmtFp8E4m3;
};
bool pack_attn_chain(const TrunkGemvIn& q, const RopeRingFusedIn& ring, vmling::Dispatch* out,
                     uint32_t* pos_offsets, uint32_t* ring_pos_offset, std::string* why,
                     vmling::Dispatch* q_out = nullptr, vmling::Dispatch* ring_out = nullptr);
bool pack_rope_ring_fused(const RopeRingFusedIn& in, vmling::Dispatch* out, uint32_t* pos_offsets,
                          uint32_t* ring_pos_offset, std::string* why);
// mode 0: E8M0-32 fp32 image, 1: E4M3-16 packed 288 B cmp row, 2 (VJ_DS41_IKEY_MXFP4): E8M0-32 packed MXFP4 ikey row
// [dim/2 E2M1][dim/32 UE8M0] (vj_ds41_ikey_mx4_write in vj_ds41_ikey_mx4.hsaco).
struct Fp4RowIn { uint64_t src = 0, dst = 0, src_bytes = 0, dst_bytes = 0; uint32_t rows = 1, dim = 0, mode = 0, dst_stride = 0; };
// VJ_DS41_IKEY_MXFP4=1 packed indexer-key rows (bit-identical decode of the fp32 E8M0-32 image). The kernels read
// rows as dwords, so the packed format needs dim % 128 == 0 (17 dim / 32 B per row; DS4.1: dim 128, 68 B).
inline constexpr char kIkeyMx4Object[] = "vj_ds41_ikey_mx4.hsaco";
inline constexpr char kIkeyMx4WriteSymbol[] = "vj_ds41_ikey_mx4_write";
inline constexpr char kIkeyMx4ScoreSymbol[] = "vj_ds41_idx_score_mx4";
inline constexpr uint32_t kIkeyFmtF32 = 0u, kIkeyFmtMx4 = 1u;
inline constexpr uint32_t ikey_mx4_row_bytes(uint32_t dim) { return dim / 2u + dim / 32u; }
inline constexpr uint64_t ikey_row_bytes(uint32_t dim, uint32_t fmt) {
    return fmt == kIkeyFmtMx4 ? ikey_mx4_row_bytes(dim) : uint64_t(dim) * 4u;
}
// Decodes the bound FP4 operands, including the per-token destination. Checks RAW, WAR and WAW overlap.
// True only when both launches are audited rank-local FP4 row kernels with disjoint operands; used to drop the
// AQL barrier bit between independent sibling branches.
bool independent_fp4(const kfd::AqlPrebakedDispatch& first, const kfd::AqlPrebakedDispatch& second);
bool rank_local_dispatch(const vmplan::Launch& launch);
bool pack_fp4_row(const Fp4RowIn& in, vmling::Dispatch* out, uint32_t* dst_offset, std::string* why);
struct PoolIn { uint64_t value = 0, gate = 0, norm_w = 0, pool = 0, lat = 0, value_bytes = 0, lat_bytes = 0, pool_bytes = 0;
                uint32_t pos = 0, ratio = 0, dim = 0; float eps = 1e-20f; };
bool pack_pool(const PoolIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why);
struct IdxScoreIn { uint64_t iq = 0, ikey = 0, iw = 0, score = 0, ikey_bytes = 0, score_bytes = 0; uint32_t n_max = 0, heads = 32, dim = 128; uint32_t ikey_fmt = kIkeyFmtF32; };
bool pack_idx_score(const IdxScoreIn& in, vmling::Dispatch* out, uint32_t* n_offset, std::string* why);
struct IdxSelectIn { uint64_t score = 0, sel = 0, cand_mask = 0, score_bytes = 0, sel_bytes = 0; uint32_t n = 0, flags = 0, block_size = 8, topk_blocks = 2048; };
inline constexpr uint32_t kIdxSelBuildMask = 1u, kIdxSelUseMask = 2u;
bool pack_idx_select(const IdxSelectIn& in, vmling::Dispatch* out, uint32_t* n_offset, std::string* why);
// VJ_DS41_RAW_IDX_FUSE=1: fused raw M=1 score + select (optional in-kernel fp4 iq quantiser).
struct RawIdxScoreSelectIn {
    uint64_t iq = 0, ikey = 0, iw = 0, score = 0, sel = 0, cand_mask = 0;
    uint64_t iq_bytes = 0, ikey_bytes = 0, score_bytes = 0, sel_bytes = 0, iq_raw = 0;
    uint32_t n_max = 0, heads = 0, dim = 0, flags = 0, block_size = 8, topk_blocks = 2048;
    bool fuse_fp4 = false;
    uint32_t ikey_fmt = kIkeyFmtF32;  // kIkeyFmtMx4: the vj_ds41_raw_idx_score_select_mx4 twin (dim 128)
};
bool raw_idx_fuse_on();
bool pack_raw_idx_score_select(const RawIdxScoreSelectIn& in, vmling::Dispatch* out, uint32_t* n_offset, std::string* why);
bool pack_idx_front_fused(const vjds41tail::IdxFrontArgs& in, uint64_t desc_va, vmling::Dispatch* out, std::string* why);
bool pack_idx_tail_fused(const vjds41tail::IdxTailArgs& in, vmling::Dispatch* out, std::string* why);
inline constexpr char kCsaAttnSymbol[] = "vj_ds41_csa_attn", kCsaAttnObject[] = "vj_ds41_csa_attn.hsaco";
inline constexpr char kCsaUltraSymbol[] = "vj_ds41_csa_attn_ultra", kCsaUltraObject[] = "vj_ds41_csa_attn_ultra.hsaco";
inline constexpr char kCsaFastSymbol[] = "vj_ds41_csa_fast", kCsaFastObject[] = "vj_ds41_csa_fast.hsaco";
inline constexpr uint32_t kCsaFastSinglePosCut = 513u;
// The single-WG short CSA kernels (vj_ds41_sol_csa / vj_ds41_csa_fast) accept pos <= 512 and at most n_sel = 512
// visible compressed rows cv = (pos + 1) / ratio. A ratio-1 layer (layers 20..39, kv source 20) reaches cv = 513
// already at pos = 512, so its short-kernel cut is 512, not 513; ratio 0 (window-only) and ratio >= 2 keep 513.
inline constexpr uint32_t csa_fast_single_pos_cut(uint32_t ratio) {
    if (ratio == 0u) return 513u;
    const uint64_t cv_last = 513ull * static_cast<uint64_t>(ratio) - 2ull;  // largest pos with (pos + 1) / ratio <= 512
    return static_cast<uint32_t>(cv_last < 512ull ? cv_last : 512ull) + 1u;
}
bool csa_fast_on();
inline bool csa_single_wavegroup(std::string_view symbol) {
    return symbol == kCsaUltraSymbol || symbol == kCsaFastSymbol;
}
inline constexpr char kWoAW4Symbol[] = "_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj", kWoAW4Object[] = "vj_mla_olora_w4.hsaco";
inline constexpr char kWoAW4UltraSymbol[] = "vj_mla_olora_w4_ultra", kWoAW4UltraObject[] = "vj_mla_olora_w4_ultra.hsaco";
inline constexpr char kWoAW4V2Symbol[] = "vj_mla_olora_w4_v2", kWoAW4V2Object[] = "vj_mla_olora_w4_v2.hsaco";
bool csa_olora_ultra_on();
bool olora_w4_v2_on();
bool olora_w4_v2_object_enabled(const char* object);
bool csa_olora_object_enabled(std::string_view object);

// csa_attn: a fully populated vjds41spec::MlaLatentArgs image (128 B, pos at 72). `a` is the raw 128 bytes.
struct CsaAttnIn {
    uint64_t qh = 0, win = 0, cmp = 0, sel = 0, sink = 0, rope = 0, oq = 0, status = 0;
    uint64_t qh_bytes = 0, oq_bytes = 0;
    uint64_t ws = 0;  // VJ_DS41_CSA_SPLITKV=1: vjmla_abi::kSplitWsBytes workspace (passed in MlaLatentArgs::os)
    uint32_t pos = 0, n_sel = 512, ratio = 0, src_layer = 0, win_slots = 128;
    uint32_t wph = 1;  // splits per head: 1 (v1) or 2..4 (split-KV, grid = local_heads * wph WGs of 256 threads)
    bool bf16_out = true;
    // VJ_DS41_SHARD_ATTN_TP3=1: run only the contiguous global head range [head0, head0 + local_heads) (local_heads 0 =
    // every head, head0 must be 0 then). qh is compact [local_heads][512] fp32; oq/oq stays the full [heads][512] layout
    // and foreign head rows are written as zero so wo_a reads an exact partial activation.
    uint32_t head0 = 0, local_heads = 0;
    // Nonzero only when the only consumer of oq is the rank's group-sliced wo_a.
    uint32_t ultra_groups = 0;
};
bool pack_csa_attn(const CsaAttnIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why);
// Per-token dynamic grid for the split-KV csa_attn launch: pos < 128 has at most 128 window rows and a tiny
// compressed span, so the single-WG form (64 WGs) avoids launching (and retiring) up to 192 idle split WGs.
// pos >= 128 keeps the packed wph splits per head. Returns work-items (grid_x).
inline constexpr const char* kVerifyRopeRingMObject = "vj_ds41_verify_rope_ring_m.hsaco";
inline constexpr const char* kVerifyCsaAttnMObject = "vj_ds41_verify_csa_attn_m.hsaco";
inline constexpr const char* kVerifyCsaSplitKvMObject = "vj_ds41_verify_csa_splitkv_m.hsaco";
bool verify_micro_batch_on();
using MicroResolve = std::function<bool(uint64_t, uint64_t*, uint64_t*)>;
bool pack_micro_rows(std::string_view symbol, const void* data, size_t bytes, uint32_t wg, uint32_t grid,
                     uint32_t M, const MicroResolve& resolve, vjmicro::Args& args, const char*& kernel);
bool verify_csa_m_shared_on();     // VJ_DS41_VERIFY_CSA_M_SHARED=1 single-launch M-token shared-KV attention
bool verify_batch_attn_on();
bool verify_batch_attn_long_on(); // requires the parent batch-attention opt-in
bool verify_batch_attn_object_enabled(const char* object);
inline constexpr uint32_t kCsaGridPosCut = 128u;
inline uint32_t csa_attn_grid_x(uint32_t wph, uint32_t pos, uint32_t local_heads = 64u) {
    const uint32_t active_wph = (wph > 1u && pos >= kCsaGridPosCut) ? wph : 1u;
    return (local_heads ? local_heads : 64u) * active_wph * 256u;
}

// ---- k=7 MoE (6 routed VJ_Q3_DOT8 slots + the shared VJ_Q4_DOT8 expert). Weights are ROW-INTERLEAVED images (core/subwave_upload.hpp
// planar_to_row_interleaved): q3_stride / w4_stride are the bytes of one output row (codes + scale / zero-point pairs).
// Shape contract of the gated kernels: dim % 32 == 0 and <= 5120, inter % 32 == 0, top_k == 6, slot 6 = shared expert.
bool k7_shape_supported(uint32_t dim, uint32_t inter, uint32_t top_k, std::string* why);
// vj_ds41_k7_quant: the Q8 + i32-sum activation producer of the k7 gate / up launch (the plan's int4 Sub4Activation pair is not readable by it).
struct K7QuantIn {
    uint64_t x = 0, xq = 0, xs = 0, xsum = 0, status = 0;
    uint64_t x_bytes = 0, xq_bytes = 0, xs_bytes = 0, xsum_bytes = 0;
    uint32_t dim = 0;
};
bool pack_k7_quant(const K7QuantIn& in, vmling::Dispatch* out, std::string* why);
struct RouterGemvIn {
    uint64_t x = 0, gamma = 0, w = 0, fr = 0, lg = 0, status = 0;
    uint64_t x_bytes = 0, gamma_bytes = 0, w_bytes = 0, fr_bytes = 0, lg_bytes = 0;
    uint32_t dim = 0, rows = 0;
    bool w_bf16 = false;
};
bool pack_router_gemv(const RouterGemvIn& in, vmling::Dispatch* out, std::string* why);
// Raw FFN router logits on the already-normalised fp32 fr (vj_ds41_router_logits in vj_ds41_router_gemv.hsaco,
// VJ_DS41_ZERO_VM_BLOCKS=1): exact VM GemvF32 / gemv_bf16 arithmetic, 48 B by-value RouterLogitsArgs, grid 240 WGs.
struct RouterLogitsIn {
    uint64_t x = 0, w = 0, y = 0, status = 0;
    uint64_t x_bytes = 0, w_bytes = 0, y_bytes = 0;
    uint32_t dim = 0, rows = 0;
    bool w_bf16 = false, fast = false;
};
bool pack_router_super(const RouterLogitsIn& logits, const RouterIn& route, uint64_t count,
                       vmling::Dispatch* out, std::string* why, bool ragged_table = false);
bool pack_router_onepass(const RouterLogitsIn& logits, const RouterIn& route, uint64_t count,
                         vmling::Dispatch* out, std::string* why);
bool pack_router_logits(const RouterLogitsIn& in, vmling::Dispatch* out, std::string* why);
bool verify_router_v3_on();
bool pack_verify_router_v3_logits(const vjds41routerv2::LogitsArgs& a, uint64_t object,
                                  vmengine::BatchDispatch& out);
bool pack_verify_router_v3_top6(const vjds41routerv3::Top6Args& a, uint64_t object,
                                vmengine::BatchDispatch& out);
bool pack_router_logits_r3k6(const RouterLogitsIn& logits, const RouterIn& route, uint64_t count,
                             vmling::Dispatch* out, std::string* why);
// VJ_DS41_ROUTER_136_ULTRA=1: one fused 136-row logits + Wave64 DPP Top-6 launch. Only the exact
// 136-expert / top-6 / no-top-p / uncapped shape is accepted; everything else fails closed.
bool pack_router_logits_136_ultra(const RouterLogitsIn& logits, const RouterIn& route, uint64_t count,
                                  vmling::Dispatch* out, std::string* why);
// Single-pass fused router (ops/kernels/vj_ds41_router_fused.hip, VJ_DS41_ROUTER_FUSED=1): fc + gamma + router weights + bias
// -> fr + lg (L2 logits hand-off) + top-k ids/wt. `count` is the zero-initialised arrival counter (self-reset every launch).
struct RouterFusedIn {
    uint64_t x = 0, gamma = 0, w = 0, bias = 0, fr = 0, lg = 0, ids = 0, wt = 0, count = 0, status = 0;
    uint64_t x_bytes = 0, gamma_bytes = 0, w_bytes = 0, bias_bytes = 0, fr_bytes = 0, lg_bytes = 0, ids_bytes = 0, wt_bytes = 0;
    uint32_t dim = 0, rows = 0, top_k = 0, slot_stride = 0;
    float gate_temp = 1.0f, route_scale = 1.0f, top_p = 0.0f;
    uint32_t min_k = 1, renorm_after_top_p = 0;
    uint32_t max_experts = 0;  // VEGAJET_DS41_MAX_EXPERTS cap (0 = full top_k)
    bool w_bf16 = false;
};
bool pack_router_fused(const RouterFusedIn& in, vmling::Dispatch* out, std::string* why);
struct K7GuIn {
    uint64_t gate_img = 0, up_img = 0, expert_stride = 0, sh_gate_img = 0, sh_up_img = 0;  // Q3 / Q4 row-interleaved images
    uint64_t xq = 0, xs = 0, xsum = 0, idx = 0;                                           // Q8 codes [dim], f32 scale / i32 sum per 32, i32 [6]
    uint64_t eaq = 0, eas = 0, easum = 0, status = 0;                                     // out [7][inter] i8, [7][inter/32] f32 / i32
    uint64_t xq_bytes = 0, xs_bytes = 0, xsum_bytes = 0, eaq_bytes = 0, eas_bytes = 0, easum_bytes = 0;
    uint32_t dim = 0, inter = 0, q3_stride = 0, w4_stride = 0, experts = 0;
    float swiglu_limit = 0.0f;
};
bool pack_k7_gu(const K7GuIn& in, vmling::Dispatch* out, std::string* why);
// Fused k7_gu (VJ_DS41_K7_FUSE_Q=1): reads fr fp32 [dim] and quantises it in the work-group LDS prologue,
// eliminating the standalone k7_quant launch and its Q8 HBM round-trip.
struct K7GuFusedIn {
    uint64_t gate_img = 0, up_img = 0, expert_stride = 0, sh_gate_img = 0, sh_up_img = 0;
    uint64_t x = 0, idx = 0;                                                              // fr fp32 [dim], i32 [topk]
    uint64_t eaq = 0, eas = 0, easum = 0, status = 0;                                     // out [7][inter] i8, [7][inter/32] f32 / i32
    uint64_t x_bytes = 0, eaq_bytes = 0, eas_bytes = 0, easum_bytes = 0;
    uint32_t dim = 0, inter = 0, q3_stride = 0, w4_stride = 0, experts = 0;
    float swiglu_limit = 0.0f;
    bool ultra = false, v3 = false, v2 = false, q2 = false, raw_650 = false;
};
bool pack_k7_gu_fused(const K7GuFusedIn& in, vmling::Dispatch* out, std::string* why);
struct K7DownIn {
    uint64_t down_img = 0, expert_stride = 0, sh_down_img = 0;
    uint64_t eaq = 0, eas = 0, easum = 0, idx = 0, w = 0, status = 0;
    uint32_t inter = 0, q3_stride = 0, w4_stride = 0, experts = 0;
    vmar::ArTileDesc ar{};  // by value: rows = d_model, tile_rows <= 88 (multiple of 8), n = 3 cards, FP16 wire
    // Optional VJ_DS41_K7_HC_POST=1 epilogue: after the AllReduce, hc[4][d_model] is updated in place from fo + post[4] + comb[16].
    uint64_t hc = 0, post = 0, comb = 0;
    uint64_t hc_bytes = 0, post_bytes = 0, comb_bytes = 0;
    bool ultra = false, v3 = false, v2 = false, q2 = false, raw_650 = false;
    uint64_t scratch_bytes = 0;
};
// `epoch_offset`: byte offset of ArTileDesc::epoch inside the kernarg image (the engine patches it before every token).
bool pack_k7_down(const K7DownIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why);
// Hybrid VJ_Q2_DOT8 k7 gate/up (ops/kernels/vj_ds41_k7_q2.hip, object vj_ds41_k7_q2.hsaco, VJ_DS41_HYBRID_Q2_LAYERS):
// slots 0..5 routed VJ_Q2_DOT8 gate/up against the Sub4Activation image (xq, xs); slot 6 shared W4 against the Q8
// activation (sh_xq, sh_xs, sh_xsum), writing the same [slots][inter] Q8 scratch k7_down consumes. Grid = slots*(inter/32)
// work-groups of 512 threads. slots <= 6 runs routed-only and leaves the shared operand fields unused.
struct K7Q2In {
    uint64_t gate_img = 0, up_img = 0, expert_stride = 0, sh_gate_img = 0, sh_up_img = 0;
    uint64_t xq = 0, xs = 0, sh_xq = 0, sh_xs = 0, sh_xsum = 0;
    uint64_t idx = 0, eaq = 0, eas = 0, easum = 0, status = 0;
    uint64_t xq_bytes = 0, xs_bytes = 0, sh_xq_bytes = 0, sh_xs_bytes = 0, sh_xsum_bytes = 0;
    uint64_t eaq_bytes = 0, eas_bytes = 0, easum_bytes = 0;
    uint32_t dim = 0, inter = 0, q2_stride = 0, w4_stride = 0, experts = 0, slots = 7;
    float swiglu_limit = 0.0f;
    // VJ_DS41_DSPARK_Q2_EXPERTS: DSpark mtp slots = top_k routed + 1 shared expert at slot slots-1 (e.g. 4 for top-3).
    // Default false keeps the backbone hybrid layout (slot 6 shared / slots <= 6 routed-only).
    bool last_slot_shared = false;
    // VJ_DS41_K7_FUSE_Q: xq carries fp32 fr and the q2 kernel builds the routed Sub4 and shared Q8
    // activations in LDS, removing both standalone quant launches for a hybrid layer.
    bool fuse_q = false;
};
bool pack_k7_q2(const K7Q2In& in, vmling::Dispatch* out, std::string* why);
// vj_mla_splitkv (ops/kernels/vj_mla_splitkv.hip, object vj_mla_splitkv.hsaco, ABI vjmla_abi::SplitArgs/SplitDesc):
// `desc` is the device address of a vjmla_abi::SplitDesc (128 B) and `status` the optional device u32 error word.
// Grid = heads * wph workgroups of 64 threads (heads <= 64, wph in 1..7; wph > 1 needs SplitDesc::ws != 0).
struct SplitKVIn {
    uint64_t desc = 0, status = 0;
    uint32_t heads = 0, wph = 7, flags = 0;
};
bool pack_splitkv(const SplitKVIn& in, vmling::Dispatch* out, std::string* why);

}  // namespace vegajet::vmds41
