// SPDX-License-Identifier: AGPL-3.0-only
// Host + device kernarg ABI of the Mistral 5 Nano gated DeltaProduct kernels (ops/kernels/vj_m5n_gdp.hip).
// Semantics and buffer layouts: core/m5n_gdp_reference.hpp. All kernels use workgroups of 256 threads.
//
//   vj_m5n_gdp_step        grid (nh,1,1)   m = 1..5 tokens, fused: conv, q/k L2 norm, decay/beta from x,
//                                          3 Householder updates, read, gate + RMSNorm. Writes the state
//                                          after every token to its ring slot (rollback = choose pos).
//   chunked (prefill, or a faster verify), three dispatches with the AQL barrier bit between them; calls with
//   m <= 5 keep the state after every token like step (rollback), longer ones only the final state:
//   vj_m5n_gdp_prep        grid (nh,c,1)   per (token, head) record -> rec [c][nh][kRecElems]
//   vj_m5n_gdp_recur       grid (nh,1,1)   recurrence over c tokens, raw read-out -> out, state ring
//   vj_m5n_gdp_finish      grid (nh,c,1)   gate + RMSNorm of out in place, conv_ring of the last 8 tokens
#pragma once
#include <stdint.h>

namespace vegajet::m5n {

struct GdpKA {
    uint64_t proj;       // f32 [t][proj_stride]
    uint64_t x;          // f32 [t][x_stride]   normed mixer input (decay/beta)
    uint64_t w_decay;    // int8 [nh][dim]      (Q8 rows, scale per 32 columns)
    uint64_t w_decay_d;  // f16  [nh][dim/32]
    uint64_t w_beta;     // int8 [3][nh][dim]
    uint64_t w_beta_d;   // f16  [3][nh][dim/32]
    uint64_t dt_bias;    // f32 [nh]
    uint64_t neg_exp_a;  // f32 [nh]  -exp(A_log)
    uint64_t conv_w;     // f32 [nh*704][4]
    uint64_t conv_ring;  // f32 [8][nh*704]
    uint64_t s_ring;     // f32 [8][nh][64][128]
    uint64_t o_norm;     // f32 [nh*64]
    uint64_t out;        // f32 [t][out_stride], head h at h*64
    uint64_t rec;        // f32 [c][nh][kRecElems] (chunked path only)
    uint32_t nh, dim;    // dim % 32 == 0
    uint32_t proj_stride, x_stride, out_stride;
    uint32_t pos;        // tokens already in the state (0 = fresh sequence, rings need no clearing)
    uint32_t m;          // tokens in this call: step 1..5, chunked 1..any
    uint32_t pad;
};
static_assert(sizeof(GdpKA) == 144, "GdpKA kernarg layout");

constexpr uint32_t kGdpStepMaxM = 5;    // conv history needs m + 3 <= 8 ring slots
constexpr uint32_t kGdpRecElems = 720;  // [0,512) qhat,khat0..2  [512,704) v0..2  [704] g  [705..707] beta

}  // namespace vegajet::m5n
