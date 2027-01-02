// SPDX-License-Identifier: AGPL-3.0-only
// Derived from VegaJet donor commit 2446c10989b61205bc43c609a11c6b3b9a5a22f5
// (ops/qwen4exp_launch.hpp & ops/kernels/vj_qwen4exp.hip).
// Shared kernarg ABI for gfx906 Qwen4-35B-A3B routed-MoE K-quant kernels (v2: packed ds=d+qsum0/1).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum VjGgmlType {
    VJ_GGML_Q4_K = 12,
    VJ_GGML_Q5_K = 13,
    VJ_GGML_Q6_K = 14,
};

enum VjDtype {
    VJ_DTYPE_F32  = 0,
    VJ_DTYPE_F16  = 1,
    VJ_DTYPE_BF16 = 2,
};

// Quantize [rows, K] (F32/F16/BF16) -> int8 q[rows, K] + uint2 ds[rows, K/32]
// where ds.x = float d bits, ds.y = (int16 sum(q[0..15])) | (int16 sum(q[16..31]) << 16).
// Grid: (ceil(K / 256), rows, 1), Block: (256, 1, 1)
struct VjQuantQ8KA {
    uint64_t x;
    uint64_t q;
    uint64_t ds;
    uint32_t K;
    uint32_t rows;
    uint32_t x_stride;
    uint32_t q_stride;
    uint32_t ds_stride;
    uint32_t dtype;  // VjDtype
};

// In-place GGML Q4_K / Q5_K / Q6_K routed GEMV using gfx906 v_dot4_i32_i8
// Uses G = min(32, max(8, (cols / 32) >= 32 ? 32 : ((cols / 32) >= 16 ? 16 : 8))).
// Grid: (ceil(rows / (4 * (64 / G))), slots, 1), Block: (256, 1, 1)
struct VjGemvKqKA {
    uint64_t wq;
    uint64_t xq;
    uint64_t xds;
    uint64_t y;
    uint64_t ids;
    uint32_t rows;
    uint32_t cols;
    uint32_t xq_stride;
    uint32_t xds_stride;
    uint32_t y_stride;
    uint32_t x_group;
    uint32_t num_experts;
    uint32_t pad;
};

// Fused SiLU(gate) * up + Q8 quantization:
// in[slots, 2 * inter] F32 -> q[slots, inter] int8, ds[slots, inter / 32] uint2
// Grid: (ceil(inter / 256), slots, 1), Block: (256, 1, 1)
struct VjSiluMulQuantQ8KA {
    uint64_t gate_up;
    uint64_t q;
    uint64_t ds;
    uint32_t inter;
    uint32_t slots;
    uint32_t in_stride;
    uint32_t q_stride;
    uint32_t ds_stride;
    uint32_t dtype;  // VjDtype
};

// Weighted sum over top_k experts:
// down[M, top_k, D] F32 * weights[M, top_k] F32 -> out[M, D] (F32/F16/BF16)
// Grid: (ceil(D / 256), M, 1), Block: (256, 1, 1)
struct VjWeightedSumKA {
    uint64_t down;
    uint64_t weights;
    uint64_t out;
    uint32_t D;
    uint32_t M;
    uint32_t top_k;
    uint32_t dtype;  // VjDtype
};

#ifdef __cplusplus
static_assert(sizeof(VjQuantQ8KA) == 48, "VjQuantQ8KA size mismatch");
static_assert(sizeof(VjGemvKqKA) == 72, "VjGemvKqKA size mismatch");
static_assert(sizeof(VjSiluMulQuantQ8KA) == 48, "VjSiluMulQuantQ8KA size mismatch");
static_assert(sizeof(VjWeightedSumKA) == 40, "VjWeightedSumKA size mismatch");
}
#endif
