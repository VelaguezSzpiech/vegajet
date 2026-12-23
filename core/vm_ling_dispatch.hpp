// SPDX-License-Identifier: AGPL-3.0-only
// Standalone (non-bytecode) dispatches of the bailingmoe3 (Ling-3.2-Air) token plan: the by-value kernarg structs of
// vj_kda_recur_chunk_kernel (vj_vm_kda.hsaco), vj_ling_group_router_top8_kernel (vj_vm_group_router.hsaco) and the
// vj_ling_kq_* routed-expert kernels (vj_ling_kq_moe.hsaco), packed from the VAs the engine bound to one plan launch
// (vmplan::is_standalone, core/vm_lower_bailingmoe3.hpp). Pure functions: no backend, no device, so the probe, the
// unit tests and $WORK/audit_ling_abi.py see exactly the bytes the KFD backend enqueues.
//
// Every dispatch: kernarg_bytes == sizeof(struct) == the ELF hidden_block_count_x offset (the KFD backend writes the
// v5 implicit block at align_up(kernarg_bytes, 8)); grid_x / grid_y are WORK-ITEMS (grid_x % wg_x == 0).
#pragma once

#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_ling_mla_w4_abi.hpp"

#include <cstdlib>
#include <cstring>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vegajet::vmplan {
struct TokenPlan;
}
namespace vegajet::vmar {
struct ArTileDesc;
}

namespace vegajet::vmling {

struct Dispatch {
    std::string symbol;                // kernel symbol in its code object
    std::string object;                // code object (.hsaco) holding the symbol
    uint32_t grid_x = 0, grid_y = 1;   // work-items (grid_y: workgroups along y)
    uint32_t grid_z = 1;               // workgroups along z (DS41 wo_a; every other dispatch is 1)
    uint32_t wg_x = 0;                 // work-group size (1-D)
    uint32_t kernarg_bytes = 0;        // explicit by-value struct bytes
    std::vector<uint8_t> args;         // kernarg_bytes of the struct
};

// KDA recurrence of one layer. T = 1 (decode) by default; a verify / prefill chunk passes T = the number of tokens
// in the chunk and n_snap = how many post-token states the kernel must materialise (vj_kda_recur_chunk_kernel carries
// the state in registers across its token loop and writes slot s = the state after token T-1-s, so slot 0 is the final
// state and slot T-1-accepted is the state to roll back to). All pointers are device VAs; q..be are the six
// projection outputs (FP32, this rank's heads) in one value arena, one row of `proj_row_stride` floats per token.
struct KdaIn {
    uint64_t q = 0, k = 0, v = 0, f = 0, g = 0, beta = 0;
    uint64_t conv_wq = 0, conv_wk = 0, conv_wv = 0;  // [heads*128][4] F32 taps
    uint64_t conv = 0, state = 0;                    // conv ring [3][heads*128][3], state [heads][128][128]
    uint64_t dt_bias = 0, ssm_a = 0, norm_w = 0, out = 0;
    uint32_t heads = 0;
    uint64_t q_bytes = 0, k_bytes = 0, v_bytes = 0, f_bytes = 0, g_bytes = 0, beta_bytes = 0, out_bytes = 0;
    uint64_t conv_bytes = 0, state_bytes = 0;
    uint32_t conv_slot_stride = 0, state_slot_stride = 0;  // floats between batch slots (0: one slot)
    uint32_t T = 1, n_snap = 1;                            // tokens in this chunk; snapshot slots it writes
    uint32_t proj_row_stride = 0, out_row_stride = 0;      // floats per token row (0: one row / heads*128)
    float gate_lower_bound = 0.0f, eps = 1e-6f;
};
bool pack_kda(const KdaIn& in, Dispatch* out, std::string* why);

// Group-limited sigmoid router of M tokens (512 experts, 8 groups of 64, 4 kept, top-8).
struct RouterIn {
    uint64_t logits = 0, bias = 0, ids = 0, weights = 0;
    uint64_t logits_bytes = 0, ids_bytes = 0, weights_bytes = 0;
    uint32_t M = 1, n_experts = 0, groups = 0, groups_used = 0, top_k = 0;
    bool norm_w = true, sigmoid = true;
    float scale = 1.0f;
};
bool pack_router(const RouterIn& in, Dispatch* out, std::string* why);

// Routed experts in their GGUF blocks (VJ_IQ_PACKED stream of K-quant / Q8_0 / Q4_0 rows), or a Q4_K expert
// tensor repacked at load into the native VJ_Q4_DOT8 image (VEGAJET_DENSE_W4=1 && VEGAJET_MOE_W4_DOT8=1,
// gate_dot8 / up_dot8). The images hold this rank's rows (gate / up) or this rank's K slice of every row (down),
// expert after expert.
struct KqGuIn {
    uint64_t gate = 0, up = 0, ids = 0, xq = 0, xd = 0, mid = 0;
    uint32_t gate_type = 0, up_type = 0;          // ggml types (12 Q4_K, 13 Q5_K, 14 Q6_K, 8 Q8_0, 2 Q4_0)
    uint64_t gate_image = 0, up_image = 0;        // uploaded image bytes (all experts)
    uint32_t experts = 0, rows = 0, k = 0;        // per-expert local rows, input columns
    uint32_t top_k = 0;
    uint64_t mid_bytes = 0, xq_bytes = 0, xd_bytes = 0, ids_bytes = 0;
    float clamp = 0.0f;                           // SiluClampPost limit, 0 = off
    bool gate_dot8 = false, up_dot8 = false;      // VJ_Q4_DOT8 image (Q4_K source), plane0 then FP16 scales
};
bool pack_kq_gu(const KqGuIn& in, Dispatch* out, std::string* why);

// gu + requant fused (vj_ling_kq_gu_q8_*, VJ_LING_KQ_FUSED default on): the gu operands, with the int8 codes / per-32
// scales (eq, es) that vj_ling_kq_down_* reads in place of the FP32 `mid`. rows must be a multiple of 32.
struct KqGuQ8In {
    uint64_t gate = 0, up = 0, ids = 0, xq = 0, xd = 0, q8 = 0, d = 0;
    uint32_t gate_type = 0, up_type = 0;
    uint64_t gate_image = 0, up_image = 0;
    uint32_t experts = 0, rows = 0, k = 0;
    uint32_t top_k = 0;
    uint64_t q8_bytes = 0, d_bytes = 0, xq_bytes = 0, xd_bytes = 0, ids_bytes = 0;
    float clamp = 0.0f;
    bool gate_dot8 = false, up_dot8 = false;      // VJ_Q4_DOT8 image (Q4_K source), plane0 then FP16 scales
};
bool pack_kq_gu_q8(const KqGuQ8In& in, Dispatch* out, std::string* why);

struct KqRequantIn {
    uint64_t mid = 0, q8 = 0, d = 0;
    uint64_t mid_bytes = 0, q8_bytes = 0, d_bytes = 0;
    uint32_t rows = 0, top_k = 0;
};
bool pack_kq_requant(const KqRequantIn& in, Dispatch* out, std::string* why);

struct KqDownIn {
    uint64_t w = 0, ids = 0, q8 = 0, d = 0, out = 0;
    uint32_t type = 0;
    uint64_t image = 0;
    uint32_t experts = 0, d_model = 0, k = 0, top_k = 0;  // k: this rank's K slice
    uint64_t q8_bytes = 0, d_bytes = 0, out_bytes = 0, ids_bytes = 0;
    bool dot8 = false;                            // VJ_Q4_DOT8 image (Q4_K source), plane0 then FP16 scales
};
bool pack_kq_down(const KqDownIn& in, Dispatch* out, std::string* why);

// Bytes of one GGUF row of `cols` elements of ggml type `type` (0 when the kq kernels have no variant for it).
uint64_t kq_row_bytes(uint32_t type, uint64_t cols);

// ---------------------------------------------------------------------------------------------------------
// Straight-line dense-projection phases (ops/kernels/vj_ling_straight.hip, ABI vj_ling_straight_abi.hpp).
//
// The rewrite that builds these launches is ling_straight_rewrite() below; these three packers turn the VAs it
// bound into the kernel's by-value struct. Every one of them runs one launch per phase with no in-kernel
// GridBarrier, so the residual / AllReduce contract of the bytecode phases they replace is repeated here:
//
//   * the running residual is a token-global FP32 row. ArResRmsQ8 folds `$x` into it in place inside a bytecode
//     launch (one work-group writes it, a GridBarrier separates it from the readers). A fused kernel cannot: all of
//     its work-groups stage that vector, so `hout` (= the fold) must be a *different* buffer than both inputs. The
//     rewrite therefore alternates the residual between two token-global rows ($res / $res2): a fused fold reads one
//     and writes the other, a bytecode fold (ArResRmsQ8) still folds in place.
//   * `vj_ling_kda_post_q8` performs the residual add itself (`hidden[r] = partial[r] + hidden[r]`, the same
//     operand order as residual_rms_q8's `x[i] + residual[i]`), so the block after it reads the residual with
//     delta == null. Its AllReduce tile is the row block the work-group just computed, so it reuses the ArTileDesc
//     the engine built for that launch (same partial/out VAs, same peers, same flag array, same epoch word) and only
//     re-picks `tile_rows` so one work-group owns one tile. The epoch is patched per token at the descriptor's own
//     address *and* at the by-value copy inside the kernarg struct: the device copy (RankState::ar_epoch_mirror)
//     and the host struct the KFD backend enqueues as TokenLaunch::direct_kernarg (ar_epoch_mirror_host).
// ---------------------------------------------------------------------------------------------------------

// vj_ling_kda_pre_q8: fold + RMSNorm + Q8_1 staging, then the six KDA input projections from that one staging.
struct KdaPreIn {
    uint64_t hidden = 0, delta = 0, hout = 0;  // $res (running residual), $x (previous block's output), the fold
    uint64_t gate = 0;                         // attn_norm gamma device VA; 0 when rmsnorm_absorb folded it
    uint64_t w[6] = {}, ws[6] = {}, y[6] = {}, y_bytes[6] = {};
    uint32_t rows[6] = {};
    uint32_t d = 0;       // reduction width (bailingmoe3.embedding_length)
    float eps = 0.0f;     // attention.layer_norm_rms_epsilon
};
bool pack_kda_pre(const KdaPreIn& in, Dispatch* out, std::string* why);

// vj_ling_kda_post_q8: quantize the recurrence output, run attn_output, inline BAR0 AllReduce, add the residual.
struct KdaPostIn {
    uint64_t y = 0;        // recurrence output (FP32, this rank's d_inner)
    uint64_t w = 0, ws = 0;  // attn_output [rows][k] Q8 + FP16 block scales
    uint64_t partial = 0;  // [rows] the GEMV output == the AllReduce slot of `ar`
    uint64_t hidden = 0;   // [rows] residual in and out (never aliases `partial`)
    uint64_t status = 0;   // IoBlock status word (bit 1 = an AllReduce wait timed out), 0 = unchecked
    vegajet::vmar::ArTileDesc* ar = nullptr;  // the engine's descriptor for this launch; tile_rows is re-picked
    uint64_t y_bytes = 0, partial_bytes = 0, hidden_bytes = 0;
    uint32_t k = 0;        // this rank's d_inner (11 heads: 1408, 10 heads: 1280)
    uint32_t rows = 0;     // d_model
    uint32_t cus = 0;      // compute units the tile schedule aims at (0: 60, the gfx906 count)
};
bool pack_kda_post(const KdaPostIn& in, Dispatch* out, std::string* why);

// vj_ling_kda_recur_post_q8: the recurrence (T = 1) and the post phase above in one launch (KdaRecurPostArgs).
// `r.out` carries the raw recurrence output between the two halves and must be `p.y`. `sync` is one u32 per producer
// work-group (4 per head), private to this launch and zeroed once at setup; the per-launch AllReduce epoch in `p.ar`
// is what makes a flag valid, so nothing resets it per token. VEGAJET_DENSE_W4=1 selects
// vj_ling_kda_recur_post_w4 (vj_ling_dense_w4.hsaco), same struct and grid. Refuses T != 1 and any operand the launch
// writes (o, partial, residual, flags) that shares bytes with a projection it still reads.
struct KdaRecurPostIn {
    KdaIn r;
    KdaPostIn p;
    uint64_t sync = 0, sync_bytes = 0;
};
bool pack_kda_recur_post(const KdaRecurPostIn& in, Dispatch* out, std::string* why);
uint32_t kda_recur_post_epoch_offset();  // byte offset of the AllReduce epoch word inside the kernarg struct

// vj_ling_kda_full_q8 (VEGAJET_DENSE_W4=1: vj_ling_kda_full_w4): the two launches above in one (KdaFullArgs). `pre` and
// `rp` are exactly what pack_kda_pre / pack_kda_recur_post take, with pre.y == the projections of `rp.r` and pre.hout ==
// rp.p.hidden. `pre_sync` is one u32 per projection work-group (16 per head), same contract as `rp.sync`. Refuses any
// byte shared between something the launch writes and the block inputs pre.hidden / pre.delta.
struct KdaFullIn {
    KdaPreIn pre;
    KdaRecurPostIn rp;
    uint64_t pre_sync = 0, pre_sync_bytes = 0;
};
bool pack_kda_full(const KdaFullIn& in, Dispatch* out, std::string* why);
uint32_t kda_full_epoch_offset();

// vj_ling_ffn_pre_q8: RMSNorm + the router logits (FP32, lossless BF16, or VJ_Q8_DP4A plane) + the shared-expert
// gate / up, and the Q8_1 pair (`fn, fs`) of that same normalised vector for the routed-expert kernels.
struct FfnPreIn {
    uint64_t delta = 0, hidden = 0, hout = 0, gate = 0;
    uint64_t rw = 0, logits = 0;  // router plane: F32 [rrows][d], BF16 [rrows][d], or Q8_DP4A codes+scales; logits [rrows] FP32
    uint64_t gw = 0, gs = 0, gy = 0;  // ffn_gate_shexp (Q8 rows, FP16 scales) -> gy [grows] FP32
    uint64_t uw = 0, us = 0, uy = 0;  // ffn_up_shexp
    uint64_t fn_q = 0, fn_sc = 0;      // the Q8_1 codes / FP32 block scales the routed experts read (0 = none)
    uint64_t logits_bytes = 0, gy_bytes = 0, uy_bytes = 0, fn_q_bytes = 0, fn_sc_bytes = 0;
    uint32_t d = 0, rrows = 0, grows = 0, urows = 0;
    uint32_t rbf16 = 0;  // 0 F32, 1 BF16 image (WeightRec::bf16_exact), 2 VJ_Q8_DP4A image (VEGAJET_ROUTER_Q8=1)
    float eps = 0.0f;
    // Fused group-limited top-8 router (VJ_LING_FUSE_ROUTER): `ids != 0` turns it on. The last router work-group to
    // finish its logits runs vj_ling_group_router_top8_kernel's selection and writes ids / wt (RouterIn's contract:
    // 512 experts, 8 groups, 4 kept, top-8, sigmoid). `rcount` is one zeroed u32 owned by this launch alone.
    uint64_t bias = 0, ids = 0, wt = 0, rcount = 0;   // exp_probs_b (0 = none), [top_k] int32, [top_k] FP32, u32
    uint64_t ids_bytes = 0, wt_bytes = 0;
    uint32_t n_experts = 0, groups = 0, groups_used = 0, top_k = 0;
    bool norm_w = true, sigmoid = true;
    float scale = 1.0f;
};
bool pack_ffn_pre(const FfnPreIn& in, Dispatch* out, std::string* why);

// vj_ling_ffn_pre_gu_<gate><up> (VJ_LING_FUSE_FFN_PRE_GU=1, object vj_ling_ffn_pre_gu.hsaco): vj_ling_ffn_pre_q8 with the
// fused router and vj_ling_kq_gu_q8_<gate><up> in one dispatch (FfnPreGuArgs). `pre` and `gu` are exactly what
// pack_ffn_pre / pack_kq_gu_q8 take for the two launches it replaces, with gu.ids / xq / xd == pre.ids / fn_q / fn_sc.
// `sync` is one u32 private to this launch, zeroed once; the epoch word at ffn_pre_gu_epoch_offset() must get a new,
// non-zero value before every dispatch (a stale one would let the routed experts read the previous token's inputs).
// Work-groups run unsynchronised apart from that flag: any byte shared between two written operands, or between a
// written operand and one read from outside the launch, is refused. Q8 dense planes, or the vj_ling_ffn_pre_gu_w4_*
// twins (same object) when VEGAJET_DENSE_W4=1: the shared-expert gate / up planes are then VJ_Q4_DOT8 and the routed
// K-quant experts keep reading the same Q8_1 export.
struct FfnPreGuIn {
    FfnPreIn pre;
    KqGuQ8In gu;
    uint64_t sync = 0, status = 0;  // status: IoBlock status word (bit 1 = a wait timed out), 0 = unchecked
};
bool pack_ffn_pre_gu(const FfnPreGuIn& in, Dispatch* out, std::string* why);
uint32_t ffn_pre_gu_epoch_offset();  // byte offset of the hand-off epoch inside the kernarg struct

// vj_ling_ffn_post_q8: the MoE FFN tail in one dispatch -- shared SwiGLU (+ SiluClampPost) -> Q8_1, the shared
// down projection, the top-k routed combine and the inline BAR0 AllReduce.
struct FfnPostIn {
    uint64_t gy = 0, uy = 0;            // shared-expert gate / up, raw (pre-SwiGLU), [inner]
    uint64_t dw = 0, ds = 0;            // ffn_down_shexp [rows][inner] Q8 + FP16 block scales
    uint64_t ed = 0, wt = 0;            // routed expert outputs [top_k][rows] and their weights [top_k]
    uint64_t partial = 0;               // [rows] this rank's GEMV + combine output == the AllReduce slot
    uint64_t hout = 0;                  // [rows] the block output (must not alias `partial`)
    uint64_t status = 0;                // IoBlock status word (bit 1 = an AllReduce wait timed out), 0 = unchecked
    vegajet::vmar::ArTileDesc* ar = nullptr;  // the engine's descriptor for this launch; tile_rows is re-picked
    uint64_t partial_bytes = 0, hout_bytes = 0, gy_bytes = 0, uy_bytes = 0;
    uint32_t inner = 0;                 // this rank's shared-expert intermediate (768 at TP=3)
    uint32_t rows = 0;                  // d_model
    uint32_t top_k = 0;                 // 0: shared expert only
    float clamp = 0.0f;                 // SiluClampPost limit, 0 = off
    uint32_t cus = 0;                   // compute units the tile schedule aims at (0: 60, the gfx906 count)
};
bool pack_ffn_post(const FfnPostIn& in, Dispatch* out, std::string* why);

// vj_ling_ffn_post_kq_<type> (VJ_LING_FUSE_DOWN=1, object vj_ling_ffn_post_kq.hsaco): the routed down projection and the
// FFN tail in one dispatch, one 1024-thread work-group per AllReduce tile. `post` and `down` are exactly what
// pack_ffn_post / pack_kq_down take for the two launches it replaces (`down.out` == `post.ed`, which the kernel no
// longer touches). VEGAJET_DENSE_W4=1 selects vj_ling_ffn_post_kq_w4_<type> (vj_ling_ffn_post_kq_w4.hsaco); with
// VEGAJET_MOE_W4_DOT8=1 its Q4_K routed down half reads the native VJ_Q4_DOT8 image (KqDownIn::dot8).
// Work-groups run unsynchronised, so a tile's `partial` / `hout` store may land while another work-group still reads
// its inputs: any byte overlap between those two rows and an input is refused.
bool pack_ffn_post_kq(const FfnPostIn& post, const KqDownIn& down, Dispatch* out, std::string* why);

// ---------------------------------------------------------------------------------------------------------
// Fused straight-line epilogue folds (ops/kernels/vj_ling_epilogue.hip). Two remaining bytecode activations
// are folded into one shape-generic streaming kernel each (256 threads / work-group = 8 subgroups of 32
// lanes, one subgroup per 32-element Q8_1 block; <= 20 VGPR, 0 scratch, 0 LDS, 0 flat_ops):
//
//   vj_epilogue_swiglu_q8    SwiGLU(gate, up) (+ SiluClampPost / SwigluClamp / GeGlu) -> Q8_1
//                            the shared expert of every MoE block and the dense blk.0/1 FFNs
//   vj_epilogue_mla_gate_q8  PW-22 O * sigmoid(gt) -> Q8_1 (gt per-row when kEpilogueGatePerRow)
//                            the 7 MLA blocks (blk.5,11,17,23,29,35,41 on Ling-3.2-Air)
//
// Q8_1 is the canonical rows x cols int8 payload plus rows x (cols/32) FP32 block scales that the bytecode
// ActMulQ8 / QuantizeF32 pair produced; cols must be a multiple of 32. The dispatch packers mirror the
// by-value kernarg structs (48 B each; offsets pinned in vm_ling_dispatch.cpp against the kernel's
// vjep::SwiGluArgs / MlaGateArgs). The two kEpilogue*Flag bits are lowerer metadata on an op's flags: they
// mark the exact phases the epilogue owns and never change the bytecode op's math.
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kEpilogueSwiGluFlag = 1u << 30;   // ActMulQ8 owned by vj_epilogue_swiglu_q8
inline constexpr uint32_t kEpilogueMlaGateFlag = 1u << 31;  // GatedNorm owned by vj_epilogue_mla_gate_q8

// vjep::kFlag* values (ops/kernels/vj_ling_epilogue.hip), mirrored so host callers need no device header.
inline constexpr uint32_t kEpilogueGeGlu = 1u << 0;
inline constexpr uint32_t kEpilogueSwigluClamp = 1u << 1;
inline constexpr uint32_t kEpilogueSiluClampPost = 1u << 2;
inline constexpr uint32_t kEpilogueGatePerRow = 1u << 3;

struct EpilogueSwiGluIn {
    uint64_t gate = 0, up = 0;    // f32 [rows][cols] raw gate / up projections
    uint64_t q = 0;               // i8  [rows][cols] Q8_1 payload
    uint64_t sc = 0;              // f32 [rows][cols/32] Q8_1 block scales
    uint64_t q_bytes = 0, sc_bytes = 0;
    uint32_t rows = 0, cols = 0;  // cols multiple of 32
    uint32_t flags = 0;           // kEpilogueGeGlu | kEpilogueSwigluClamp | kEpilogueSiluClampPost
    float limit = 0.0f;           // clamp limit when either clamp flag is set (must be > 0)
};
bool pack_epilogue_swiglu_q8(const EpilogueSwiGluIn& in, Dispatch* out, std::string* why);

struct EpilogueMlaGateIn {
    uint64_t o = 0, gt = 0;       // f32 [rows][cols]; gt [rows] when gate_per_row, else [rows][cols]
    uint64_t q = 0;               // i8  [rows][cols] Q8_1 payload
    uint64_t sc = 0;              // f32 [rows][cols/32] Q8_1 block scales
    uint64_t q_bytes = 0, sc_bytes = 0;
    uint32_t rows = 0, cols = 0;  // cols multiple of 32
    bool gate_per_row = false;    // vjep::kFlagGatePerRow: one sigmoid gate per row (MLA head)
};
bool pack_epilogue_mla_gate_q8(const EpilogueMlaGateIn& in, Dispatch* out, std::string* why);

// Work-groups one epilogue launch needs for rows x cols (0 when the shape is invalid or the work-item grid
// would overflow uint32). Dispatch::grid_x is work-items = this * 256.
uint32_t epilogue_work_groups(uint32_t rows, uint32_t cols);

// ---------------------------------------------------------------------------------------------------------
// M-token verify of the standalone dispatches (VEGAJET_LING_VERIFY=2..6).
//
// expand_verify() turns ONE packed M = 1 dispatch (the exact struct bytes the token path enqueues) into the dispatches
// that run the same phase for M consecutive tokens over the batch arena: value v of token m lives at
// batch_values + (v - values) * batch_M + m * bytes(v), the layout of every batched kernel (VmEngine::prefill_chunk).
// Dense weights are streamed once for all M tokens; the recurrence is one vj_kda_recur_chunk_kernel launch with T = M.
//
// Two forms per phase:
//   fused    VerifyEnv::fused names the kernels of vj_ling_verify_m.hsaco (ops/kernels/vj_ling_verify_abi.hpp): one launch
//            per M = 1 launch (two for ffn_pre), the AllReduce folded in, and the routed experts read once per DISTINCT
//            expert of the M tokens. Q8 dense planes only; row m is bit-identical to the M = 1 kernel run on token m.
//   unrolled a name `fused` does not know (object not built, *_w4 dense planes): the vj_vm_* batch kernels and the
//            interpreter, with the routed experts once per token.
// VJ_LING_FUSE_KDA_POST / VJ_LING_FUSE_DOWN / VJ_LING_FUSE_FFN_PRE_GU launches are split back into their two phases in
// either form.
//
// Recurrent state: the live KDA state and conv ring are only READ. The launch writes the state after token M-1-s into
// snapshot slot s (n_snap = M), so after `acc` accepted drafts the engine commits slot M-1-acc. Until then a failed or
// rejected verify leaves the sequence exactly where it was.
//
// Pure (no backend): the engine probes every launch with value_bytes set at setup and keeps the serial verify when any
// launch has a shape this cannot express.
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxVerifyTokens = 6;

struct VerifyKernels {  // kernel objects; 0 = not loaded
    uint64_t gemm_q8 = 0, gemm_w4a8 = 0, gemm_f32 = 0, gemm_bf16 = 0;
    uint64_t rms_q8 = 0, quant = 0, moe_combine = 0, router = 0;
};

struct VerifyEnv {
    uint64_t values = 0, values_bytes = 0;   // the M = 1 value arena
    uint64_t batch_values = 0;               // its batch image
    uint32_t batch_M = 0;                    // token rows per value in that image
    uint64_t scratch = 0;                    // verify_scratch_bytes(batch_M) device bytes, 16 B aligned
    VerifyKernels k;
    // kernel object of a vj_ling_verify_m.hsaco kernel (or of a phase kernel a fused launch is split into), 0 = not loaded
    std::function<uint64_t(const std::string&)> fused;
    // live recurrent region -> its snapshot buffer (batch_M contiguous slots), 0 = none
    std::function<uint64_t(uint64_t live_va)> snapshot;
    // setup probe only: bytes of the plan value starting at a VA (0 = not a value). When set, every token stride used
    // is checked against the value it walks.
    std::function<uint64_t(uint64_t va)> value_bytes;
};

struct VerifyStep {
    enum class Kind : uint8_t {
        Kernel,     // one dispatch: kernel_object, grid_*, wg_x, args
        Interp,     // `ops` on vj_vm_ffn_block (one phase: every op is independent of the others)
        AllReduce,  // the launch's own AllReduce over M rows (vj_vm_batch_ar_kernel, engine descriptor)
    };
    Kind kind = Kind::Kernel;
    uint64_t kernel_object = 0;
    uint32_t grid_x = 0, grid_y = 1, wg_x = 256;
    bool barrier = true;  // false: independent of the step before it
    // != 0: byte offset in `args` of an inline ArTileDesc. The caller fills in this chunk's cards, epoch, wire flag and
    // receive-bank pitch; partial / out (batch rows), rows (of ONE token) and tile_rows are set here.
    uint32_t ar_at = 0;
    // BAR0 collective preflight metadata (core/vj_preflight_guards.hpp). For an inline AllReduce, ar_at != 0 also
    // marks this step as a BAR0 collective; the epoch/tile fields are filled by the DS41 expander when known.
    bool system_collective = false;
    bool bar0_tropical = false;
    uint32_t bar0_tiles = 0;
    uint32_t bar0_epoch = 0;
    uint32_t bar0_epoch_stream = 0;
    uint64_t bar0_va = 0;
    std::vector<uint8_t> args;
    std::vector<vegajet::vm::VjVmOpDesc> ops;
};

uint64_t verify_scratch_bytes(uint32_t batch_M);
// Every name expand_verify may ask VerifyEnv::fused for.
const std::vector<std::string>& verify_kernel_names();

// `d`: the packed M = 1 dispatch; `self`: its kernel object (re-used by the launches that keep their kernel).
bool expand_verify(const Dispatch& d, uint64_t self, const VerifyEnv& env, uint32_t M, std::vector<VerifyStep>* out,
                   std::string* why);

// Snapshot slot holding the state after `accepted` drafts of an M-token verify (root + accepted tokens consumed).
inline uint32_t verify_commit_slot(uint32_t M, uint32_t accepted) { return M - 1u - accepted; }

// The straight-line rewrite of a bailingmoe3 (KDA + MLA) token plan: replaces the dense-projection phases the
// bytecode VM streams at ~135 GB/s with the three kernels above. Every replacement keeps the launch it rewrites
// ordered exactly as before; the only structural changes are the split of a bytecode phase into "the ops another
// kernel still needs" plus one standalone launch, and the residual alternation described above. Returns false and
// fills `why` when the plan has a shape the kernels cannot take (the caller keeps the bytecode plan).
// `fuse_kda` / `fuse_ffn` select the phase families (VJ_LING_STRAIGHT_KDA / VJ_LING_STRAIGHT_FFN, both default on);
// a family that is off keeps the bytecode launch it had, which is also the A/B reference for bit parity.
// `fuse_router` (VJ_LING_FUSE_ROUTER, default on; needs fuse_ffn) folds the Kernel::LingRouter launch that follows a
// MoE block's vj_ling_ffn_pre_q8 into that dispatch: the MoeRouterTopK op moves into the LingFfnPre launch (after a
// phase break, it reads the logits the same launch wrote) and the standalone router dispatch disappears. Off, the
// router stays a launch of its own: the bit-parity reference (ids / wt are bit-identical either way).
// `fuse_recur_post` (needs fuse_kda; default off) merges each Kernel::Kda launch with the LingKdaPost launch right
// after it into one Kernel::LingKdaRecurPost launch (vj_ling_kda_recur_post_q8). The merged launch keeps reading the
// six projections until its last op: they are defined by the kda_pre launch, so the value arena would otherwise be
// free to place `gn` on top of one of them while other work-groups of the same dispatch still read it.
// VJ_LING_FUSE_FFN_PRE_GU=1 (read here; needs fuse_router, the two-launch K-quant lowering and Q8 / W4 dense planes) also
// moves the routed gate / up launch behind the router into the LingFfnPre launch. eq / es are then values of the launch that
// reads the residual, and vmflow::allocate never lets two values of one launch share bytes.
// `fuse_kda_full` (needs fuse_kda, implies fuse_recur_post; default off) also pulls the LingKdaPre launch in front into
// it: one Kernel::LingKdaFull launch (vj_ling_kda_full_q8) per KDA block. The attn_output partial moves from `$x`, which
// is the block input this dispatch reads, to a value of its own (`ao`).
bool ling_straight_rewrite(vmplan::TokenPlan* plan, bool fuse_kda, bool fuse_ffn, std::string* why,
                           std::vector<std::string>* log, bool fuse_router = false,
                           bool fuse_recur_post = false, bool fuse_kda_full = false);

// VJ_LING_W4_MLA_STRAIGHT: the opt-in straight-line W4 MLA path (ops/kernels/vj_ling_mla_w4.hip). Default ON
// whenever VEGAJET_DENSE_W4=1; set VJ_LING_W4_MLA_STRAIGHT=0 to disable it (the engine then fails closed rather
// than letting a bytecode MLA launch decode Q4 dense projections as Q8). Never active without VEGAJET_DENSE_W4=1.
inline bool mla_w4_straight_on() {
    const char* d = std::getenv("VEGAJET_DENSE_W4");
    if (!(d && std::strcmp(d, "1") == 0)) return false;
    const char* e = std::getenv("VJ_LING_W4_MLA_STRAIGHT");
    return !(e && std::strcmp(e, "0") == 0);
}

// Packers of the four straight-line W4 MLA phases (ops/kernels/vj_ling_mla_w4.hip). Each returns one by-value
// Dispatch whose kernarg_bytes == sizeof(vjling::straight::MlaW4Args); grid_x is work-items (wg_x 256).
bool pack_mla_proj_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why);
bool pack_mla_post_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why);
bool pack_mla_latent_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why);
bool pack_mla_out_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why);

// Audits the epilogue-owned holdout phases of a rewritten plan: dense blk.0/1 and shared-expert ActMulQ8
// (kEpilogueSwiGluFlag) and the MLA PW-22 GatedNorm (kEpilogueMlaGateFlag). Returns false only when a
// marked phase is malformed; records every owned phase in `log`. Called by ling_straight_rewrite.
bool ling_epilogue_rewrite(vmplan::TokenPlan* plan, std::string* why, std::vector<std::string>* log);

// ---------------------------------------------------------------------------------------------------------
// Rank-0 blk.<nextn> (MTP) fast draft path (ops/kernels/vj_ling_straight.hip, vj_ling_mtp_*_q8).
//
// The interpreter row of blk.42 was 28 non-barrier ops / 14 in-kernel GridBarriers in 5 launches. These eight
// streaming kernels keep the exact arithmetic of the bytecode ops they replace (the fast Q8 GEMV orders of
// vj_vm_mla_block / vj_vm_ffn_block, the F32 MlaAbsorb / LatentAttention value path, the group router logits)
// while removing every grid barrier. All operands live in one host-built, device-uploaded MtpFastDesc; each
// dispatch only carries its address and the row position (MtpRowArgs, 16 B).
// ---------------------------------------------------------------------------------------------------------
struct alignas(8) MtpQ8Proj {
    uint64_t w, ws, y;
    uint32_t rows, cols;
};
static_assert(sizeof(MtpQ8Proj) == 32, "MtpQ8Proj ABI size");
struct alignas(8) MtpFastDesc {
    uint64_t x_va, res_va, res2_va, status_va;
    uint32_t d, nwg_vm;
    float eps;
    uint32_t pad0;
    uint64_t attn_gamma;
    MtpQ8Proj proj[5];
    uint64_t kv_norm_gamma, kvn_va, qp_va, kpe_va, kpe_invf, qa_va, kb_w;
    uint32_t nope, kv_lora, rope, heads;
    uint32_t kb_aux0, kv_page_tokens;
    uint64_t cache_k, cache_v, page_table;
    uint64_t lat_query, lat_rot_query, lat_latent, lat_rot_key, lat_value_proj, lat_out, lat_ws;
    uint32_t lat_heads, lat_rank, lat_rot_dim, lat_output_dim;
    float lat_scale;
    uint32_t lat_flags, lat_vq8;
    uint64_t o_va, gt_va;
    uint64_t attn_out_w, attn_out_ws, attn_out_y;
    uint32_t attn_out_rows, attn_out_cols, gn_flags, gn_pad;
    uint64_t ffn_gamma, fn_q_va, fn_sc_va;
    uint64_t router_w, router_logits;
    uint32_t router_rows, router_cols, router_bf16, router_pad;
    uint64_t sg_w, sg_ws, sg_y;
    uint32_t sg_rows, sg_pad;
    uint64_t su_w, su_ws, su_y;
    uint32_t su_rows, su_pad;
    uint32_t shared_act_flags;
    float shared_act_eps;
    uint64_t sdown_w, sdown_ws, sdown_y;
    uint32_t sdown_rows, sdown_cols, sdown_pad0, sdown_pad1;
    uint64_t ids_va, wt_va;
    uint64_t rg_w, rg_ws, ru_w, ru_ws, eg_y, eu_y;
    uint64_t rg_w_stride, rg_s_stride, ru_w_stride, ru_s_stride;
    uint32_t r_act_rows, r_cols, r_k, r_experts;
    uint32_t routed_act_flags;
    float routed_act_eps;
    uint32_t rpad0, rpad1;
    uint64_t rd_w, rd_ws, ed_y;
    uint64_t rd_w_stride, rd_s_stride;
    uint32_t rd_rows, rd_cols, rd_pad0, rd_pad1;
    uint64_t headnorm_gamma, hn_va, hs_va;
    uint64_t efq_va, efs_va;   // Sub4Activation (int4 + float2{d,d*sum}) pair for VEGAJET_DENSE_W4=1, else 0
    uint32_t w4_mode, w4_pad;  // 1 = VJ_Q4_DOT8 dense + Q4_DOT8/Sub4 routed fast kernels (31-op template)
};
static_assert(sizeof(MtpFastDesc) == 864, "MtpFastDesc ABI size (mirrors the device struct in vj_ling_straight.hip)");
struct alignas(8) MtpRowArgs { uint64_t desc; uint32_t pos; uint32_t pad; };
static_assert(sizeof(MtpRowArgs) == 16, "MtpRowArgs ABI size");

// Parse the per-row interpreter template (mst->serial_prog_host / serial_side_host) of a KDA+MLA nextn block into
// the straight-line descriptor. Returns false and fills `why` on any shape/format the eight kernels do not cover
// (the caller then keeps the existing interpreter row path unchanged).
bool mtp_build_fast_desc(const std::vector<vm::VjVmOpDesc>& serial_prog, const std::vector<uint8_t>& side,
                         uint32_t side_bytes, uint64_t res2_va, uint64_t status_va, uint32_t nwg_vm,
                         MtpFastDesc* out, std::string* why);

}  // namespace vegajet::vmling
