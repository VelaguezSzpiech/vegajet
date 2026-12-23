// SPDX-License-Identifier: AGPL-3.0-only
// Shared host/device ABI for DS4.1 GSQ-RCO IQ1_M dense projection kernels (Q5_K, Q8_0, BF16).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vegajet::ds41_iq1m_dense_abi {

constexpr uint32_t kDenseAbiMagic = 0x444E5331u; // "DNS1"

// General Q5_K or Q8_0 GEMV args (80 bytes).
// Grid: x = ceil(rows / 8), y = m_tokens * n_groups (group = y % n_groups, tok = y / n_groups), block = 256.
struct alignas(8) DenseQuantArgs {
    uint64_t w_ptr;            // raw GGML Q5_K (176 B/256) or Q8_0 (34 B/32) weights
    uint64_t x_q;              // int8[M][x_q_stride]
    uint64_t x_s;              // float[M][x_s_stride]
    uint64_t x_sum8;           // int16[M][x_sum8_stride] (used by Q5_K dmin term; 0 OK for Q8_0)
    uint64_t y_out;            // float[M][y_stride]
    uint32_t rows;             // rows per group
    uint32_t cols;             // cols per group (multiple of 256 for Q5_K, multiple of 32 for Q8_0)
    uint32_t m_tokens;         // 1..N
    uint32_t n_groups;         // 1 for normal GEMV; 2 or 3 for GroupSplit323 attn_output_a
    uint32_t x_q_stride;       // bytes per token in x_q
    uint32_t x_s_stride;       // floats per token in x_s
    uint32_t x_sum8_stride;    // int16s per token in x_sum8
    uint32_t y_stride;         // floats per token in y_out
    uint32_t add_to_out;       // 0 = store, 1 = y += acc
    uint32_t abi;
};
static_assert(sizeof(DenseQuantArgs) == 80, "DenseQuantArgs ABI mismatch");

// Fused Q5_K Shared Expert Gate + Up + Clamped SwiGLU args (88 bytes).
// Grid: x = ceil(rows / 8), y = m_tokens, block = 256.
struct alignas(8) DenseQ5kGuArgs {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t x_q;
    uint64_t x_s;
    uint64_t x_sum8;
    uint64_t y_out;
    uint32_t rows;             // 768
    uint32_t cols;             // 5120 (multiple of 256)
    uint32_t m_tokens;
    uint32_t x_q_stride;
    uint32_t x_s_stride;
    uint32_t x_sum8_stride;
    uint32_t y_stride;
    float    clamp;
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(DenseQ5kGuArgs) == 88, "DenseQ5kGuArgs ABI mismatch");

// BF16 x FP32 GEMV args (56 bytes).
// Grid: x = ceil(rows / 8), y = m_tokens, block = 256.
struct alignas(8) DenseBf16Args {
    uint64_t w_ptr;            // raw BF16 [rows, cols]
    uint64_t x_f32;            // float[M][x_stride]
    uint64_t y_out;            // float[M][y_stride]
    uint32_t rows;
    uint32_t cols;             // multiple of 64
    uint32_t m_tokens;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t add_to_out;
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(DenseBf16Args) == 56, "DenseBf16Args ABI mismatch");

// Exact FP32-activation Q5_K or Q8_0 GEMV args (56 bytes, zero activation quantization).
// Grid: x = ceil(rows / 8), y = m_tokens * n_groups, block = 256.
struct alignas(8) DenseF32Args {
    uint64_t w_ptr;            // raw GGML Q5_K (176 B/256) or Q8_0 (34 B/32) weights
    uint64_t x_f32;            // float[M][x_stride]
    uint64_t y_out;            // float[M][y_stride]
    uint32_t rows;             // rows per group
    uint32_t cols;             // cols per group (multiple of 256)
    uint32_t m_tokens;         // 1..N
    uint32_t n_groups;         // 1 for normal GEMV; 2 or 3 for GroupSplit323 attn_output_a
    uint32_t x_stride;         // floats per token in x_f32
    uint32_t y_stride;         // floats per token in y_out
    uint32_t add_to_out;       // 0 = store, 1 = y += acc
    uint32_t abi;
};
static_assert(sizeof(DenseF32Args) == 56, "DenseF32Args ABI mismatch");

// Exact FP32-activation Fused Q5_K Shared Expert Gate + Up + Clamped SwiGLU args (64 bytes).
// Grid: x = ceil(rows / 8), y = m_tokens, block = 256.
struct alignas(8) DenseQ5kGuF32Args {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t x_f32;
    uint64_t y_out;
    uint32_t rows;             // 768
    uint32_t cols;             // 5120 (multiple of 256)
    uint32_t m_tokens;
    uint32_t x_stride;
    uint32_t y_stride;
    float    clamp;
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(DenseQ5kGuF32Args) == 64, "DenseQ5kGuF32Args ABI mismatch");

} // namespace vegajet::ds41_iq1m_dense_abi
