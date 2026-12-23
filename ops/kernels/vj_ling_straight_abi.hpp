// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of the straight-line bailingmoe3 (Ling-3.2-Air) decode kernels.
//
// Every kernel takes exactly ONE by-value struct at kernarg offset 0.  sizeof() is a multiple of 8, so the
// implicit block (hidden_block_count_x) starts exactly at the launcher's kernarg_bytes and
// `llvm-readelf --notes` shows kernarg_bytes == hbcx for every entry point.
//
// Conventions shared with the VegaJet VM (core/vm_lower_bailingmoe3.cpp, ops/kernels/vj_universal_vm*.hiph):
//   * a Q8 weight plane is `int8_t[rows][cols]`, row-major (ptr0 of a GemvQ8Dp4a op);
//   * its scale plane is `uint16_t[rows][cols/32]`, an FP16 block scale (ptr1 of the same op);
//   * an activation is `int8_t[cols]` + `float[cols/32]` (ptr2 / ptr3), i.e. an FP32 block scale;
//   * `cols` is always a multiple of 32 for these operands (2560 / 1408 / 1280 / 768 / 512).
//
// There is no in-place hidden-state update anywhere: a kernel reads `hidden`/`delta` and writes `hout`, and
// `hout` must not alias either input of the same launch.  The VM can update the residual in place because
// only work-group 0 ever touches it and a GridBarrier separates the write from the consumers; a fused kernel
// where all 176..320 work-groups stage that vector themselves cannot, so the fold gets its own destination.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_fp16.h>             // __half2float / __ushort_as_half used by vj_vm_ar.hpp
#endif
#include "ops/kernels/vj_vm_ar.hpp"   // vegajet::vmar::ArTileDesc (the BAR0 AllReduce descriptor)
#include "ops/kernels/vj_ling_abi.hpp"  // vjling::KdaArgs (the recurrence half of vj_ling_kda_recur_post_q8)

namespace vjling {
namespace straight {

constexpr uint32_t kThreads   = 256u;   // every straight kernel: 4 waves of 64
constexpr uint32_t kRowsPerWg = 8u;     // one row per half-wave, 32 lanes per row
constexpr uint32_t kMaxD      = 2560u;  // bailingmoe3.embedding_length
constexpr uint32_t kMaxInner  = 1536u;  // <= 12 KDA heads x head_dim 128 (TP=3: 11 / 11 / 10)
constexpr uint32_t kMaxFfnInner = 768u; // shared-expert intermediate per rank (Ling-3.2-Air at TP=3)
constexpr uint32_t kProjCount = 6u;     // attn_q, attn_k, attn_v, ssm_f_a, ssm_g_a, ssm_beta

// ---------------------------------------------------------------------------------------------------------
// 1. vj_ling_kda_pre_q8 -- RMSNorm(hidden) -> Q8_1 staged once in LDS, then all six KDA input
//    projections from that one staging (attn_q / attn_k / attn_v / ssm_f_a / ssm_g_a / ssm_beta).
//
// `hidden` is the running residual (hidden state row, FP32, [d]).  `delta` is the previous block's output when
// the caller has not folded it in yet (null = already folded, the steady state of this pipeline, because
// vj_ling_kda_post_q8 performs the residual add).  `norm_w` is the RMSNorm gamma; null means the loader
// absorbed it into the six weight planes (core/rmsnorm_absorb.hpp), which is the fast path: the int8 codes are
// then taken from the raw residual and rsqrt(mean(x^2)+eps) folds into the block scales.
// ---------------------------------------------------------------------------------------------------------
struct KdaPreArgs {
    const float*    hidden;                 //   0  [d]
    const float*    delta;                  //   8  [d] or null
    float*          hout;                   //  16  [d] or null: hidden + delta (must not alias the two above)
    const float*    norm_w;                 //  24  [d] or null (absorbed)
    const int8_t*   wq[kProjCount];         //  32  [rows[c]][d] signed Q8 weights
    const uint16_t* ws[kProjCount];         //  80  [rows[c]][d/32] FP16 block scales
    float*          y[kProjCount];          // 128  [rows[c]] outputs (FP32, pre-conv / pre-bias)
    uint32_t        rows[kProjCount];       // 176
    uint32_t        d;                      // 200  reduction width (2560)
    float           eps;                    // 204  attention.layer_norm_rms_epsilon
};                                          // 208
static_assert(sizeof(KdaPreArgs) % 8 == 0, "kernarg struct must be a multiple of 8 bytes");
static_assert(offsetof(KdaPreArgs, rows) == 176 && offsetof(KdaPreArgs, d) == 200, "KdaPreArgs ABI");

// ---------------------------------------------------------------------------------------------------------
// 2. vj_ling_kda_post_q8 -- quantize the KDA recurrence output y -> Q8_1, run attn_output
//    ([rows][k] x k -> rows) and finish with the inline BAR0 AllReduce + residual add, one launch.
//
// rows = 2560 (d_model), k = this rank's d_inner (11 heads: 1408, 10 heads: 1280).  The kernel runs one
// work-group per AllReduce tile, so the row block a work-group reduces is exactly the row block it just
// computed: no cross-work-group dependency, no grid barrier, no co-residency assumption.
// `hidden` is updated in place because each row belongs to exactly one work-group.
// `status` (may be null) follows the codebase's IoBlock convention: a bounded AllReduce wait that times out
// sets bit 1 and the tile's residual add is skipped, so a lost peer can never look like a valid hidden state.
// ---------------------------------------------------------------------------------------------------------
struct KdaPostArgs {
    const float*                y;          //   0  [k] recurrence output (gated + RMS-normed), FP32
    const int8_t*               w;          //   8  [rows][k] attn_output signed Q8 weights
    const uint16_t*             ws;         //  16  [rows][k/32] FP16 block scales
    float*                      partial;    //  24  [rows] this rank's GEMV partial == AR scratch == AR out
    float*                      hidden;     //  32  [rows] residual in, residual + AllReduce(sum) out
    uint32_t*                   status;     //  40  rank IO status word (bit 1 = an AllReduce wait timed out)
    vegajet::vmar::ArTileDesc   ar;         //  48  (128 B) push-only dual-BAR descriptor (alignas(16))
    uint32_t                    k;          // 176
    uint32_t                    rows;       // 180
    uint32_t                    pad[2];     // 184
};                                          // 192
static_assert(sizeof(KdaPostArgs) % 8 == 0, "kernarg struct must be a multiple of 8 bytes");
static_assert(offsetof(KdaPostArgs, ar) == 48 && offsetof(KdaPostArgs, k) == 176, "KdaPostArgs ABI");

// ---------------------------------------------------------------------------------------------------------
// 2b. vj_ling_kda_recur_post_q8 -- vj_kda_recur_chunk_kernel (T = 1) + vj_ling_kda_post_q8 in ONE launch.
//
// Work-group roles (256 threads each; gridDim.x = kda_recur_post_grid()):
//   [0, n_prod)            recurrence: kRecurWgsPerHead work-groups per head, 32 state rows each. Writes the state
//                          rows in place and the raw recurrence output o (before ssm_norm / the output gate) into
//                          r.out, then publishes sync[wg] = post.ar.epoch.
//   [0, tiles)             post: waits for every producer flag, forms y from o (RMS * ssm_norm * sigmoid(g)),
//                          quantizes it and runs its own attn_output tile + AllReduce + residual, as kda_post does.
//   [shift_wg0, grid)      conv ring shift: also after every producer flag, because the kRecurWgsPerHead
//                          work-groups of a head all read the same (in-place updated) conv window.
// Producers never wait and are the lowest work-group ids (dispatched first), so the waits always resolve: there is
// no co-residency assumption.
//
// `sync` is one u32 per producer, owned by this launch (one array per KDA layer) and never reset: a flag counts
// only when it EQUALS this launch's AllReduce epoch, which the engine patches per token (unique per layer and token,
// never 0). There is therefore no counter to drift and no stale value that could satisfy a later token.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kRecurWgsPerHead = 4u;   // 128 state rows per head / 32 rows per work-group
constexpr uint32_t kMaxRecurHeads   = kMaxInner / 128u;
constexpr uint32_t kMaxRecurProd    = kMaxRecurHeads * kRecurWgsPerHead;   // 48: one wave polls every flag

struct alignas(16) KdaRecurPostArgs {
    vjling::KdaArgs             r;          //   0  (152 B) T == 1, n_snap == 1, conv_out == conv_in; out = raw o [k]
    uint32_t*                   sync;       // 152  [n_prod] producer epoch flags
    KdaPostArgs                 post;       // 160  (192 B) y is unused (formed in LDS from r.out)
    uint32_t                    n_prod;     // 352  heads * kRecurWgsPerHead
    uint32_t                    shift_wg0;  // 356  first conv-shift work-group: max(n_prod, tiles)
    uint32_t                    pad[2];     // 360
};                                          // 368
static_assert(sizeof(KdaRecurPostArgs) == 368, "KdaRecurPostArgs ABI size");
static_assert(offsetof(KdaRecurPostArgs, sync) == 152 && offsetof(KdaRecurPostArgs, post) == 160 &&
              offsetof(KdaRecurPostArgs, n_prod) == 352, "KdaRecurPostArgs ABI");

// ---------------------------------------------------------------------------------------------------------
// 2c. vj_ling_kda_full_q8 -- the whole KDA block in ONE launch: vj_ling_kda_pre_q8 + vj_ling_kda_recur_post_q8.
//
// Work-group roles (256 threads each; gridDim.x = n_pre + kda_recur_post_grid()):
//   [0, n_pre)        projections: fold + RMSNorm + Q8_1 staging, then rows [8 wg, 8 wg + 8) of each of the six planes
//                     (one pass: n_pre == rows / 8). Publishes pre_sync[wg] = rp.post.ar.epoch and retires.
//   [n_pre, grid)     the roles of KdaRecurPostArgs, renumbered from n_pre. A recurrence work-group of head h first waits
//                     for the flags of the 16 projection work-groups holding h's 128 channels and of the one holding
//                     beta[h], so a head starts as soon as its own rows are done.
// Every tile / conv-shift work-group waits for every recurrence flag, and those cover every projection flag: nothing
// the post phase writes (partial, residual) can land before the last read of hidden / delta.
// Forward progress: projection work-groups never wait and are dispatched first. After them the rule is the one of
// KdaRecurPostArgs: a recurrence work-group keeps its slot for the post phase, so n_prod of them must be resident.
//
// `pre.hout` must be `rp.post.hidden` (the fold is the row the residual add updates). `rp.post.partial` must not be the
// block input `pre.delta`, which the two-launch form allows ($x).
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kPreWgsPerHead = 128u / kRowsPerWg;                 // 16
constexpr uint32_t kMaxFullPre    = kMaxRecurHeads * kPreWgsPerHead;   // 192

struct KdaFullArgs {
    KdaRecurPostArgs            rp;         //   0  (368 B) r.proj + r.off_* == pre.y[]
    KdaPreArgs                  pre;        // 368  (208 B)
    uint32_t*                   pre_sync;   // 576  [n_pre] projection epoch flags, the contract of KdaRecurPostArgs::sync
    uint32_t                    n_pre;      // 584  heads * kPreWgsPerHead
    uint32_t                    pad;        // 588
};                                          // 592
static_assert(sizeof(KdaFullArgs) == 592 && offsetof(KdaFullArgs, pre) == 368 && offsetof(KdaFullArgs, pre_sync) == 576 &&
              offsetof(KdaFullArgs, n_pre) == 584, "KdaFullArgs ABI");

// ---------------------------------------------------------------------------------------------------------
// 3. vj_ling_ffn_pre_q8 -- hout = hidden + delta, RMSNorm, then in ONE launch
//      (a) the router logits  logits[rr] = W_router[rr][d] . fr  (F32 or BF16 plane),
//      (b) the shared-expert gate and up projections (Q8_1 x Q8_0 -> FP32, or VJ_Q4_DOT8 under VEGAJET_DENSE_W4=1),
//      (c) the Q8_1 codes + FP32 block scales of the same normalized vector (`fn, fs`), which is what the
//          routed-expert kernels read. Emitting them here is what removes the extra bytecode launch per FFN
//          block: the single LDS staging of the folded residual feeds all of (a), (b) and (c).
//
// The router plane is BF16 when `rbf16 == 1`: measured bit-exact against the GGUF F32 tensors for all 41
// blocks (router_bf16_check.json), which halves the only replicated per-layer weight in the stack.
// `rbf16 == 2` (VEGAJET_ROUTER_Q8=1) is the VJ_Q8_DP4A router image: plane 0 = [rrows][d] signed int8 codes
// (row stride d) at `rw`, plane 1 = [rrows][d/32] FP16 block scales immediately after it at rw + rrows*d.
// `logits` is FP32 (the group-limited sigmoid router needs it lossless); `gy` / `uy` are the raw pre-SwiGLU
// outputs, exactly what gemv_q8_experts writes before vm::ActMulQ8.
//
// Two normalisations of the same staged vector are computed, because the ops this kernel replaces do not share
// one: the Q8_1 codes / scales use the ArResRmsQ8 order (stride kThreads, the four wave partials summed in
// order) and the FP32 router input uses the RmsF32 order (stride 64, every wave reduces the whole vector).
// Both are rsqrtf(mean(x^2) + eps); they differ only by the summation order, and each is reproduced here so the
// outputs are byte-identical to the bytecode plan it replaces. The Q8 router path uses the already-staged Q8_1
// codes / scales directly (the ArResRmsQ8 order) and skips the FP32 router input staging.
// ---------------------------------------------------------------------------------------------------------
struct FfnPreArgs {
    const float*    delta;                  //   0  [d] or null (the previous block's output, not yet folded)
    const float*    hidden;                 //   8  [d] the running residual
    float*          hout;                   //  16  [d] or null: hidden + delta (must not alias the two above)
    const float*    norm_w;                 //  24  [d] or null (absorbed)
    const void*     rw;                     //  32  router plane: F32 [rr][d], BF16 [rr][d], or Q8_DP4A [rr][d] codes + scales
    float*          logits;                 //  40  [rr]
    const int8_t*   gw;                     //  48  ffn_gate_shexp [gr][d]
    const uint16_t* gs;                     //  56
    float*          gy;                     //  64  [gr]
    const int8_t*   uw;                     //  72  ffn_up_shexp [ur][d]
    const uint16_t* us;                     //  80
    float*          uy;                     //  88  [ur]
    int8_t*         fn_q;                   //  96  [d] Q8_1 codes of the same normalized vector, or null
    float*          fn_sc;                  // 104  [d/32] their FP32 block scales, or null
    uint32_t        d;                      // 112
    uint32_t        rrows;                  // 116  router rows (0 = no router, e.g. dense blocks 0/1)
    uint32_t        grows;                  // 120
    uint32_t        urows;                  // 124
    uint32_t        rbf16;                  // 128  0 F32, 1 BF16, 2 VJ_Q8_DP4A (VEGAJET_ROUTER_Q8=1)
    float           eps;                    // 132
    // ---- fused group-limited top-8 router (VJ_LING_FUSE_ROUTER; ids == null: off, logits only) ----------
    // The last router work-group to finish its logits (a per-launch arrival counter, reset by that work-group)
    // runs vj_ling_group_router_top8_kernel's selection on the 512 logits of this launch and writes ids / wt,
    // which removes the standalone router dispatch of every MoE block. Requires rrows == 512.
    uint32_t        rnorm_w;                // 136  expert_weights_norm (RouterArgs::norm_w)
    float           rscale;                 // 140  expert_weights_scale (RouterArgs::w_scale)
    const float*    rbias;                  // 144  exp_probs_b.bias [512] or null (RouterArgs::bias)
    int32_t*        ids;                    // 152  [8] routed expert ids, or null (router not fused)
    float*          wt;                     // 160  [8] routing weights
    uint32_t*       rcount;                 // 168  arrival counter (one u32, 0 between launches), this launch only
};                                          // 176
static_assert(sizeof(FfnPreArgs) % 8 == 0, "kernarg struct must be a multiple of 8 bytes");
static_assert(offsetof(FfnPreArgs, fn_q) == 96 && offsetof(FfnPreArgs, d) == 112 && offsetof(FfnPreArgs, rbf16) == 128,
              "FfnPreArgs ABI");
static_assert(offsetof(FfnPreArgs, rnorm_w) == 136 && offsetof(FfnPreArgs, rbias) == 144 &&
              offsetof(FfnPreArgs, rcount) == 168, "FfnPreArgs fused-router ABI");
static_assert(sizeof(FfnPreArgs) == 176, "FfnPreArgs ABI size");

// Router work-group geometry (matches the VM fast path: 64 lanes per row, 4 rows per work-group).
constexpr uint32_t kRouterRowsPerWg = 4u;
// VEGAJET_ROUTER_Q8=1 router geometry: one row per half-wave (32 lanes/row, v_dot4_i32_i8 against the Q8_1 x),
// 2 rows per wave64, 8 rows per work-group. 512 router rows then take 64 work-groups instead of 128, leaving
// 112 shared-expert work-groups inside the same 240-work-group resident grid (64 router + 64 routed + 112 shared).
constexpr uint32_t kRouterRowsPerWgQ8 = 8u;
// Shared-expert gate / up work-group geometry: 32 rows per work-group (4 per half-wave) so Ling-3.2-Air's
// 1536 shared rows take 48 work-groups instead of 192.  With 128 router + 64 routed (n_gu) + 48 shared the
// fused vj_ling_ffn_pre_gu grid is exactly 240 work-groups = 100% resident on the 60 CUs at t=0.
constexpr uint32_t kSharedRowsPerWg = 32u;
// The resident work-group budget the Q8-router grid fill targets (60 CUs x 4 WGs/CU, the existing tuning).
constexpr uint32_t kRouterResidentWgs = 240u;
// The fused router is built for exactly the vj_ling_group_router_top8_kernel shape: 512 experts = 8 groups of 64,
// 4 groups kept, top-8. 512 router rows / 4 rows per work-group = 128 router work-groups.
constexpr uint32_t kFusedRouterExperts = 512u;

// Work-group counts.  kda_pre_grid covers every row of one of the five equal KDA input projections in a
// single pass (8 rows per work-group), which is what makes the LDS staging cost 1/6th of a re-staging per
// projection; it is capped at the 4-wave residency limit (4 work-groups x 60 CUs).
inline uint32_t kda_pre_grid(uint32_t rows5) {
    const uint32_t groups = (rows5 + kRowsPerWg - 1u) / kRowsPerWg;
    return groups < 240u ? groups : 240u;
}
// One AllReduce tile per work-group, and the vmar flag array holds at most 64 tiles
// (kPeerFlagU32Stride = 64 x 64 B lines).  tile_rows is rounded up to a multiple of 8 so the FP16 wire
// variant of ar_push_tile / ar_reduce_tile (cache-policy bit 0x40000000) is selectable.
inline uint32_t kda_post_tile_rows(uint32_t rows, uint32_t cus) {
    uint32_t tiles = cus > 64u ? 64u : (cus ? cus : 1u);
    uint32_t tr = (rows + tiles - 1u) / tiles;
    tr = (tr + 7u) & ~7u;
    while (tr && (rows + tr - 1u) / tr > 64u) tr += 8u;   // never exceed the 64-tile flag array
    return tr;
}
inline uint32_t kda_post_grid(uint32_t rows, uint32_t tile_rows) {
    return (rows + tile_rows - 1u) / tile_rows;
}
// vj_ling_kda_recur_post_q8: the producer / tile work-groups, then one conv-shift thread per conv channel.
inline uint32_t kda_recur_shift_wg0(uint32_t n_prod, uint32_t tiles) { return n_prod > tiles ? n_prod : tiles; }
inline uint32_t kda_recur_post_grid(uint32_t heads, uint32_t tiles) {
    return kda_recur_shift_wg0(heads * kRecurWgsPerHead, tiles) + (3u * heads * 128u + kThreads - 1u) / kThreads;
}
inline uint32_t ffn_pre_router_wgs(uint32_t rrows, uint32_t rbf16) {
    if (!rrows) return 0u;
    const uint32_t rpw = (rbf16 == 2u) ? kRouterRowsPerWgQ8 : kRouterRowsPerWg;
    return (rrows + rpw - 1u) / rpw;
}
inline uint32_t ffn_pre_grid(uint32_t rrows, uint32_t grows, uint32_t urows) {
    const uint32_t r = ffn_pre_router_wgs(rrows, 0u);
    const uint32_t s = (grows + urows + kSharedRowsPerWg - 1u) / kSharedRowsPerWg;
    return r + s;
}
// VEGAJET_ROUTER_Q8=1 grid: 64 router WGs instead of 128; the freed resident slots become shared-expert WGs
// (`n_gu` is the routed-expert WG count of a fused pre_gu launch, 0 for a standalone pre launch).
inline uint32_t ffn_pre_grid_router_q8(uint32_t rrows, uint32_t grows, uint32_t urows, uint32_t n_gu) {
    const uint32_t r = ffn_pre_router_wgs(rrows, 2u);
    const uint32_t total = grows + urows;
    uint32_t s = (total + kSharedRowsPerWg - 1u) / kSharedRowsPerWg;
    const uint32_t used = r + n_gu;
    if (kRouterResidentWgs > used) {
        const uint32_t fill = kRouterResidentWgs - used;
        if (fill > s) s = fill;
    }
    const uint32_t cap = (total + kRowsPerWg - 1u) / kRowsPerWg;  // at most one row per half-wave slot
    if (cap && s > cap) s = cap;
    return r + s;
}

// ---------------------------------------------------------------------------------------------------------
// 4. vj_ling_ffn_post_q8 -- the MoE FFN tail in ONE launch: the shared expert's SwiGLU (+ SiluClampPost) and
//    quantisation to Q8_1, its down projection, the top-k routed combine, the inline BAR0 AllReduce and the
//    write of the block output.
//
// It replaces the bytecode launch whose ops are
//     ActMulQ8 (sq,ss<sg,su) | GemvQ8Dp4a ffn_down_shexp (sd<sq,ss) | MoeExpertCombine ($x<ed,wt,sd) | ArTile
// i.e. ActMulF32 -> Q8_1 -> the shared down GEMV -> sum_k w_k ed_k + the shared expert -> the TP AllReduce.
// One work-group per AllReduce tile, and the tile is exactly the row block that work-group computes, so there
// is no grid barrier and no cross-work-group dependency (the vj_ling_kda_post_q8 discipline).
//
// `partial` is both this rank's GEMV+combine output and the AllReduce slot (`ar.out == ar.partial`): the tile is
// reduced in place, in card order, and the row block is then written to `hout` (the block output). No residual
// is added here -- the FFN output lands in `$x` and the next block's norm folds it, exactly as MoeExpertCombine
// left it. `status` (may be null) is the rank's IO status word: a timed-out AllReduce wait sets bit 1 and the
// tile's write is skipped, so a lost peer can never look like a valid block output.
// ---------------------------------------------------------------------------------------------------------
struct FfnPostArgs {
    const float*                gy;         //   0  [inner] shared-expert gate, raw (pre-SwiGLU)
    const float*                uy;         //   8  [inner] shared-expert up, raw
    const int8_t*               dw;         //  16  [rows][inner] ffn_down_shexp, signed Q8
    const uint16_t*             ds;         //  24  [rows][inner/32] FP16 block scales
    const float*                ed;         //  32  [top_k][rows] routed expert outputs, or null
    const float*                wt;         //  40  [top_k] routing weights, or null
    float*                      hout;       //  48  [rows] block output (must not alias partial)
    float*                      partial;    //  56  [rows] GEMV+combine output == the AllReduce slot
    uint32_t*                   status;     //  64  rank IO status word (bit 1 = an AllReduce wait timed out)
    vegajet::vmar::ArTileDesc   ar;         //  80  (128 B) push-only dual-BAR descriptor (alignas 16)
    uint32_t                    inner;      // 208
    uint32_t                    rows;       // 212  (= d_model)
    uint32_t                    top_k;      // 216
    float                       clamp;      // 220  SiluClampPost limit (0 = no clamp)
    uint32_t                    pad[4];     // 224 -> 240
};                                          // 240
static_assert(sizeof(FfnPostArgs) % 8 == 0, "kernarg struct must be a multiple of 8 bytes");
static_assert(offsetof(FfnPostArgs, ar) == 80 && offsetof(FfnPostArgs, inner) == 208, "FfnPostArgs ABI");
static_assert(sizeof(FfnPostArgs) == 240, "FfnPostArgs ABI size");

// One AllReduce tile per work-group, tile_rows a multiple of 8 so the FP16 wire variant of ar_push_tile /
// ar_reduce_tile is selectable, and never more than the 64 tiles the vmar flag array holds.
inline uint32_t ffn_post_tile_rows(uint32_t rows, uint32_t cus) {
    uint32_t tiles = cus > 64u ? 64u : (cus ? cus : 1u);
    uint32_t tr = (rows + tiles - 1u) / tiles;
    tr = (tr + 7u) & ~7u;
    while (tr && (rows + tr - 1u) / tr > 64u) tr += 8u;
    return tr;
}
inline uint32_t ffn_post_grid(uint32_t rows, uint32_t tile_rows) { return (rows + tile_rows - 1u) / tile_rows; }

// ---------------------------------------------------------------------------------------------------------
// 5. vj_ling_ffn_post_kq_<type> (ops/kernels/vj_ling_kq_moe.hip, VJ_LING_FUSE_DOWN) -- vj_ling_kq_down_<type> folded
//    into vj_ling_ffn_post_q8: one launch less per MoE block.
//
// Both structs are embedded unchanged, so `post.ar.epoch` keeps the FfnPostArgs offset the engine patches per token.
// One 1024-thread work-group (16 waves: the per-CU wave count four 256-thread down work-groups have) owns one
// AllReduce tile and computes the routed rows of that tile for all top_k experts itself. The routed outputs live in
// its LDS; `post.ed` / `dn.out` are never read or written. No byte one work-group writes is read by another one.
// ---------------------------------------------------------------------------------------------------------
struct FfnPostKqArgs {
    FfnPostArgs      post;                  //   0  (240 B)
    VjLingKqDownArgs dn;                    // 240  (80 B)
};                                          // 320
static_assert(sizeof(FfnPostKqArgs) == 320 && offsetof(FfnPostKqArgs, post) == 0 && offsetof(FfnPostKqArgs, dn) == 240,
              "FfnPostKqArgs ABI");
constexpr uint32_t kPostKqThreads  = 1024u;
constexpr uint32_t kPostKqMaxTopK  = 8u;    // one expert slot per wave; 16 waves = two 8-row blocks per slot
constexpr uint32_t kPostKqMaxTile  = 64u;   // rows per AllReduce tile the LDS holds (48 for Ling-3.2-Air)

// ---------------------------------------------------------------------------------------------------------
// 6. vj_ling_ffn_pre_gu_<gate><up> (ops/kernels/vj_ling_ffn_pre_gu.hip, VJ_LING_FUSE_FFN_PRE_GU) -- vj_ling_ffn_pre_q8
//    (with the fused router) and vj_ling_kq_gu_q8_<gate><up> in ONE launch: one launch less per MoE block.
//
// Both structs are embedded unchanged. Work-group roles (256 threads each; gridDim.x = ffn_pre_grid() + n_gu;
// Ling-3.2-Air TP=3: 128 router + 48 shared + 64 routed = 240 work-groups, 100% resident at t=0):
//   [0, router_wgs)             router rows; work-group 0 also exports the Q8_1 pair gu.xq / gu.xd. The last one to
//                               arrive runs the top-8, writes gu.ids and then publishes *sync = epoch.
//   [router_wgs, +n_gu)         routed experts: work-group router_wgs + i waits for *sync == epoch, drops its L1 and
//                               runs expert slot i % 8, scale group i / 8 exactly as vj_ling_kq_gu_q8_* does.
//   [router_wgs + n_gu, grid)   shared-expert gate / up rows.
// The routed experts stream more bytes per work-group than any other role, so they sit in front of the shared expert
// and are resident when the flag arrives. One flag covers the codes, the scales and the ids: every router work-group
// drains its stores before it bumps `rcount`, and only the last arrival publishes.
//
// Forward progress: the router work-groups never wait and have the lowest ids (dispatched first); besides, the n_gu
// (64) waiting work-groups cannot fill a card (LDS admits 4 of these work-groups per CU).
//
// `sync` is one u32 private to this launch and never reset: it counts only when it EQUALS `epoch`, which the engine
// advances per token (never 0). A wait that times out sets status bit 1 and leaves eq / es alone.
// ---------------------------------------------------------------------------------------------------------
struct FfnPreGuArgs {
    FfnPreArgs       pre;                   //   0  (176 B) ids / wt / rcount are required
    VjLingKqGuQ8Args gu;                    // 176  (112 B) ids == pre.ids, xq == pre.fn_q, xd == pre.fn_sc, nslots == 8
    uint32_t*        sync;                  // 288  producer epoch flag
    uint32_t*        status;                // 296  rank IO status word
    uint32_t         epoch;                 // 304  patched per token
    uint32_t         n_gu;                  // 308  nslots * rows / 32
};                                          // 312
static_assert(sizeof(FfnPreGuArgs) == 312 && offsetof(FfnPreGuArgs, gu) == 176 && offsetof(FfnPreGuArgs, sync) == 288 &&
              offsetof(FfnPreGuArgs, epoch) == 304, "FfnPreGuArgs ABI");

}  // namespace straight
}  // namespace vjling
