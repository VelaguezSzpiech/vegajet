// SPDX-License-Identifier: AGPL-3.0-only
// Cycle 5 structural wait-free attention fusion ABIs (all <= 112 B, fit Launch::ka[256]).
//   1. Q8sQnormQbKbKA: 1 launch replacing query_norm + q_b + k_b (-84 launches/step, zero spin-waits).
//   2. Q8sValOutKA:    1 launch replacing values + out (-42 launches/step, zero spin-waits).
#pragma once
#include "core/hy41_step_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_abi.hpp"

namespace vegajet::hy41 {

constexpr uint64_t kQ8sQbKbDoneBytes = 32u * 4u;                         // 128 B zeroed, self-resetting
constexpr uint64_t kQ8sValOutTmpBytes = uint64_t(kMaxHeads) * kDim * 4u; // 270,336 B (264 KiB, L2-resident)
constexpr uint64_t kQ8sValOutDoneBytes = 8u * 4u;                        // 32 B zeroed, self-resetting

struct alignas(8) Q8sQnormQbKbKA {
    QueryNormKA qn;   // 64 B: qa, kv, qa_norm, kv_norm, rope, cache, qr, pos, sparse
    uint64_t w_qb;    // q8s packed q_b slice for this rank (nh*256 x 1024)
    uint64_t w_kb;    // q8s packed k_b slice for this rank (nh*512 x 192)
    uint64_t q;       // float[nh * 256] (written for all tiles, glc-read by last-man-standing k_b)
    uint64_t qh;      // float[nh * 576] (output: 512 absorbed + 64 RoPE per head)
    uint64_t done;    // uint32_t[32] zeroed before first step, self-resetting to 0
    uint32_t nh;      // heads on this rank (22/21 win, 11/10 spr)
    uint32_t pad;
};
static_assert(sizeof(Q8sQnormQbKbKA) == 112);

struct alignas(8) Q8sValOutKA {
    uint64_t lat;     // float[nh * 512]
    uint64_t v_b;     // q8s packed v_b (nh*256 x 512)
    uint64_t gate;    // float[nh * 256]
    uint64_t w_out;   // q8s packed out (3072 x nh*256), standard q8s layout
    uint64_t partial; // float[3072] output
    uint64_t tmp;     // float[nh * 3072] scratch (264 KiB max)
    uint64_t done;    // uint32_t[8] zeroed before first step, self-resetting to 0
    uint32_t nh;      // heads on this rank (22/21 win, 11/10 spr)
    uint32_t pad;
};
static_assert(sizeof(Q8sValOutKA) == 64);

}  // namespace vegajet::hy41
