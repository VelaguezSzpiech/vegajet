// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_ds41_verify_seed.hpp"
#include "ops/kernels/vj_ds41_fused_math.hpp"

namespace {
// Every input is rewritten between verify windows, often by kfd_step_inputs.
// Bypass cached vector loads so replay cannot consume the previous window's bytes.
template <class T>
__device__ __forceinline__ T input_word(uint64_t va, uint64_t i) {
    return __builtin_nontemporal_load(vjgc<T>(va) + i);
}
}

extern "C" __global__ __launch_bounds__(vjds41seed::kThreads)
void vj_ds41_verify_seed(vjds41seed::Args a) {
    const uint32_t m = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.cols) return;
    const uint32_t i = m * a.cols + c;
    if (a.res) vjg<uint32_t>(a.res)[i] = 0;
    if (a.hc) {
        const uint32_t word = input_word<uint32_t>(a.x, i);
        for (uint32_t h = 0; h < a.streams; ++h)
            vjg<uint32_t>(a.hc)[(m * a.streams + h) * a.cols + c] = word;
    }
    if (a.premix && c < 4) vjg<uint32_t>(a.premix)[m * 4 + c] = vjds41seed::premix_word(c);
    __builtin_amdgcn_s_waitcnt(0);
}

// VJ_DS41_VERIFY_ZERO_HOST=1: host uploads only the raw ggml Q8_0 rows (34 B / 32 cols).
// Decoding uses the same fp16 -> fp32 widening and int8 * scale multiply as dec_q8_0.
extern "C" __global__ __launch_bounds__(vjds41seed::kThreads)
void vj_ds41_verify_seed_q8(vjds41seed::Q8Args a) {
    const uint32_t m = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.cols) return;
    const uint64_t rb = vjds41seed::q8_row_bytes(a.cols);
    const uint64_t base = uint64_t(m) * rb + uint64_t(c >> 5) * 34u;
    const uint16_t dh = input_word<uint16_t>(a.q8, base / 2u); // little endian; blocks are 2-byte aligned
    const float d = vjf::h2f(dh);
    const int8_t q = input_word<int8_t>(a.q8, base + 2u + (c & 31u));
    const float val = static_cast<float>(q) * d;
    const uint32_t i = m * a.cols + c;
    if (a.x) vjg<float>(a.x)[i] = val;
    if (a.res) vjg<uint32_t>(a.res)[i] = 0;
    if (a.hc) {
        for (uint32_t h = 0; h < a.streams; ++h)
            vjg<float>(a.hc)[(m * a.streams + h) * a.cols + c] = val;
    }
    if (a.premix && c < 4) vjg<uint32_t>(a.premix)[m * 4 + c] = vjds41seed::premix_word(c);
    __builtin_amdgcn_s_waitcnt(0);
}

// Raw zero-host BF16 embedding seed: widens raw BF16 row (2 B/col) into F32 x/res/hc/premix.
extern "C" __global__ __launch_bounds__(vjds41seed::kThreads)
void vj_ds41_verify_seed_bf16(vjds41seed::Q8Args a) {
    const uint32_t m = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.cols) return;
    const uint32_t i = m * a.cols + c;
    const uint32_t bits = static_cast<uint32_t>(input_word<uint16_t>(a.q8, i)) << 16;
    if (a.x) vjg<uint32_t>(a.x)[i] = bits;
    if (a.res) vjg<uint32_t>(a.res)[i] = 0;
    if (a.hc) {
        for (uint32_t h = 0; h < a.streams; ++h)
            vjg<uint32_t>(a.hc)[(m * a.streams + h) * a.cols + c] = bits;
    }
    if (a.premix && c < 4) vjg<uint32_t>(a.premix)[m * 4 + c] = vjds41seed::premix_word(c);
    __builtin_amdgcn_s_waitcnt(0);
}

namespace {
__device__ __forceinline__ float zh_e4m3(uint8_t x) {
    const uint8_t ax = x & 0x7fu;
    if (ax == 0x7fu) return vjf::as_f32(0x7fc00000u);
    const uint32_t e = (ax >> 3) & 0x0fu, m = ax & 0x07u;
    if (e == 0u) {
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return (x & 0x80u) ? -mag : mag;
    }
    return vjf::as_f32((uint32_t(x & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20));
}
__device__ __forceinline__ float zh_e8m0(uint8_t e) {
    if (e == 0xffu) return vjf::as_f32(0x7fc00000u);
    return vjf::as_f32(e == 0u ? 0x00400000u : (static_cast<uint32_t>(e) << 23));
}
// Exact host decode_row_bf16 NaN rule (NaN -> 0xffff) and RNE rounding.
__device__ __forceinline__ uint16_t zh_bf16(float v) {
    uint32_t u = vjf::as_u32(v);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) return 0xffffu;
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
}  // namespace

// VJ_DS41_VERIFY_ZERO_HOST=1: expand raw assembled Engram rows [M][cols][row_bytes]
// (payload dim bytes + ceil(dim/32) e8m0 scale bytes) into the fp32 [M][cols][dim]
// $en<layer> image. blockIdx.x = column, blockIdx.y = token, one 256-thread WG per row.
extern "C" __global__ __launch_bounds__(256)
void vj_ds41_verify_enraw(vjds41seed::EngramRawArgs a) {
    const uint32_t m = blockIdx.y, c = blockIdx.x;
    if (m >= a.M || c >= a.cols) return;
    const uint32_t row = m * a.cols + c;
    const uint64_t sb = uint64_t(row) * a.row_bytes;
    const uint64_t db = uint64_t(row) * a.dim;
    for (uint32_t d = threadIdx.x; d < a.dim; d += blockDim.x) {
        const float v = zh_e4m3(input_word<uint8_t>(a.src, sb + d)) *
                        zh_e8m0(input_word<uint8_t>(a.src, sb + a.dim + (d >> 5)));
        vjg<uint32_t>(a.dst)[db + d] = static_cast<uint32_t>(zh_bf16(v)) << 16;
    }
}
