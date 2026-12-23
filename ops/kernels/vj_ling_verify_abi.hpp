// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of the M-token (M = 2..4) bailingmoe3 verify kernels (ops/kernels/vj_ling_verify_m.hip), used by the
// device code, the host expansion (core/vm_ling_dispatch.cpp, expand_verify) and the CPU parity test.
//
// Every struct embeds the M = 1 struct of the phase it batches, unchanged, and adds the token count. Token m of an
// operand whose M = 1 value is `n` elements wide starts m * n elements after token 0 (the batch arena's layout), so the
// embedded widths are also the token strides and no further stride is passed, with one exception: KdaPreMArgs::y_stride.
// Weight planes, biases, gammas, `status` and the arrival counter have no token dimension.
//
// `ar` (KdaPostArgs / FfnPostArgs): `rows` stays the rows of ONE token; token m occupies rows [m * rows, +rows) of
// partial, out and each rx slot, and reserved[1] must hold the chunk's receive-bank pitch (>= M * rows).
#pragma once

#include "ops/kernels/vj_ling_abi.hpp"
#include "ops/kernels/vj_ling_straight_abi.hpp"

namespace vjling {
namespace straight {

constexpr uint32_t kVerifyMaxM = 4u;
// One work-group is 4 token lanes of 256 threads. The activation staging of token m runs on threads [256 m, +256) with
// the thread -> element mapping of the 256-thread M = 1 kernels, so every FP32 reduction keeps its M = 1 order; the
// weight rows are then spread over all 16 waves.
constexpr uint32_t kVerifyThreads = 1024u;
constexpr uint32_t kVerifyRowsPerWg = 32u;        // Q8 rows per pass: one per half-wave
constexpr uint32_t kVerifyRouterRowsPerWg = 16u;  // router rows per work-group: one per wave

struct KdaPreMArgs {            // vj_ling_kda_pre_{q8,w4}_m
    KdaPreArgs p;               //   0  (208 B)
    uint32_t   y_stride[6];     // 208  floats between token rows of y[c] (beta is written at the wide stride KdaArgs needs)
    uint32_t   M;               // 232
    uint32_t   pad;             // 236
};
static_assert(sizeof(KdaPreMArgs) == 240 && offsetof(KdaPreMArgs, M) == 232, "KdaPreMArgs ABI");

struct KdaPostMArgs {           // vj_ling_kda_post_{q8,w4}_m
    KdaPostArgs p;              //   0  (192 B)
    uint32_t    M;              // 192
    uint32_t    pad[3];
};
static_assert(sizeof(KdaPostMArgs) == 208 && offsetof(KdaPostMArgs, M) == 192, "KdaPostMArgs ABI");

// vj_ling_kda_recur_post_{q8,w4}_m: the T = M recurrence (vj_kda_recur_chunk_kernel, one work-group per head) and
// vj_ling_kda_post_{q8,w4}_m in ONE launch. The embedded KdaRecurPostArgs is the M = 1 form; the packer patches its
// KdaArgs for the chunk (T = n_snap = M, snapshot pointers and slot strides) and appends the token count. `post.y`
// is the recurrence output token 0, as in the M = 1 struct. Producer flags: one u32 per kRecurWgsPerHead rows of a
// head (a.n_prod), all published by that head's work-group. One work-group per head owns four 256-thread row groups;
// the post phase keeps the 1024-thread token lanes of KdaPostMArgs, so row m of every output is the M = 1 bit pattern.
struct KdaRecurPostMArgs {
    KdaRecurPostArgs rp;        //   0  (368 B, alignas(16))
    uint32_t         M;         // 368
    uint32_t         pad[3];
};
static_assert(sizeof(KdaRecurPostMArgs) == 384 && offsetof(KdaRecurPostMArgs, rp) == 0 &&
              offsetof(KdaRecurPostMArgs, M) == 368, "KdaRecurPostMArgs ABI");

struct FfnPreMArgs {            // vj_ling_ffn_shexp_{q8,w4}_m and vj_ling_router_m: the two halves of vj_ling_ffn_pre_q8
    FfnPreArgs p;               //   0  (176 B)
    uint32_t   M;               // 176
    uint32_t   pad;
};
static_assert(sizeof(FfnPreMArgs) == 184 && offsetof(FfnPreMArgs, M) == 176, "FfnPreMArgs ABI");

struct FfnPostMArgs {           // vj_ling_ffn_post_{q8,w4}_m
    FfnPostArgs p;              //   0  (240 B)
    uint32_t    M;              // 240
    uint32_t    pad[3];
};
static_assert(sizeof(FfnPostMArgs) == 256 && offsetof(FfnPostMArgs, M) == 240, "FfnPostMArgs ABI");

// vj_ling_ffn_post_kq_m_<type> / vj_ling_ffn_post_kq_w4_m_<type>: vj_ling_kq_down_m_<type> folded into
// vj_ling_ffn_post_{q8,w4}_m. One work-group per AllReduce tile computes the routed rows of that tile for the union of
// the M tokens' experts; their outputs live in its LDS, so `p.post.ed` / `p.dn.out` are never read or written.
struct FfnPostKqMArgs {
    FfnPostKqArgs p;            //   0  (320 B)
    uint32_t      M;            // 320
    uint32_t      pad[3];
};
static_assert(sizeof(FfnPostKqMArgs) == 336 && offsetof(FfnPostKqMArgs, M) == 320, "FfnPostKqMArgs ABI");

// Work-groups of the projection kernels: one per 32-row block, at most one per compute unit (a work-group is 16 waves).
inline uint32_t verify_blocks(uint32_t rows) { return (rows + kVerifyRowsPerWg - 1u) / kVerifyRowsPerWg; }
inline uint32_t verify_grid(uint32_t blocks, uint32_t cus) { return blocks < cus ? blocks : cus; }

// vj_ling_kda_recur_post_{q8,w4}_m geometry: one producer work-group per head (1024 threads, four 256-thread row
// groups), then the AllReduce tiles, then one conv-shift thread per conv channel (3 * heads * 128). Producer and tile
// work-groups overlap exactly as in the M = 1 fused launch.
inline uint32_t kda_recur_post_m_prod(uint32_t heads) { return heads; }
inline uint32_t kda_recur_post_m_shift_wg0(uint32_t heads, uint32_t tiles) { return heads > tiles ? heads : tiles; }
inline uint32_t kda_recur_post_m_grid(uint32_t heads, uint32_t tiles) {
    return kda_recur_post_m_shift_wg0(heads, tiles) + (3u * heads * 128u + kVerifyThreads - 1u) / kVerifyThreads;
}

}  // namespace straight

// Routed experts: grid.y = M * nslots routed (token, slot) pairs. The pair that names an expert first (lowest token)
// owns it and computes every token that routed to it from one read of the weights; the other pairs' work-groups exit.
struct alignas(8) VjLingKqGuQ8MArgs {   // vj_ling_kq_gu_q8_m_*
    VjLingKqGuQ8Args b;                 //   0  (112 B)
    uint32_t         M;                 // 112
    uint32_t         pad;
};
static_assert(sizeof(VjLingKqGuQ8MArgs) == 120u, "kernarg bytes must be exact");
struct alignas(8) VjLingKqDownMArgs {   // vj_ling_kq_down_m_*
    VjLingKqDownArgs b;                 //   0  (80 B)
    uint32_t         M;                 //  80
    uint32_t         pad;
};
static_assert(sizeof(VjLingKqDownMArgs) == 88u, "kernarg bytes must be exact");

}  // namespace vjling
