// SPDX-License-Identifier: AGPL-3.0-only
// Compact POD kernel arguments (all <= 96 bytes, fit inside Launch::ka[256]) for the
// zero-extra-VRAM q8s attention-matrix, Engram, layer-0 dense, and GPU repack kernels.
#pragma once
#include "ops/kernels/hy41/vj_hy41_q8s_abi.hpp"
#include "core/hy41_step_abi.hpp"

namespace vegajet::hy41 {

// 1..4 Q8_0 matrices sharing one activation vector x (cols = 3072 = 48 records, rows % 64 == 0).
struct alignas(8) Q8sInKA {
    uint64_t x;
    uint32_t nseg, pad;
    uint32_t wg_end[kQ8sMaxSeg];  // cumulative tiles (rows/64); unused = 0xffffffff
    uint64_t w[kQ8sMaxSeg];
    uint64_t y[kQ8sMaxSeg];
};
static_assert(sizeof(Q8sInKA) == 96);

// Single q8s matrix (rows % 64 == 0, cols % 64 == 0). mode in {kQ8sStore, kQ8sAdd, kQ8sSwiGlu}.
// tmp = 0 for SPLIT == 1; for SPLIT > 1, tmp holds (rows/64) * kQ8sTmp bytes zeroed once before first use.
struct alignas(8) Q8sOneKA {
    uint64_t w, x, y, tmp;
    uint32_t rows, cols;
    uint32_t mode, pad;
};
static_assert(sizeof(Q8sOneKA) == 48);

// Wait-free 2-way K-split ValuesKA: tmp holds nh * 4 * kQ8sTmp bytes zeroed once before first use.
struct alignas(8) Q8sValSplitKA {
    ValuesKA v;
    uint64_t tmp;
};
static_assert(sizeof(Q8sValSplitKA) == 48);

// GPU native Q8_0 -> q8s repacker (same byte size, zero extra weight VRAM).
struct alignas(8) Q8RepackKA {
    uint64_t src, dst;
    uint32_t rows, cols;  // both multiples of 64
};
static_assert(sizeof(Q8RepackKA) == 24);

// GPU native gate + up -> interleaved q8s kQ8sSwiGlu repacker (even rows = gate, odd rows = up).
struct alignas(8) Q8RepackSwiGluKA {
    uint64_t src_gate, src_up, dst;
    uint32_t out_rows, cols;  // out_rows multiple of 32, cols multiple of 64
};
static_assert(sizeof(Q8RepackSwiGluKA) == 32);

}  // namespace vegajet::hy41
