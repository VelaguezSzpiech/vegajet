// SPDX-License-Identifier: AGPL-3.0-only
// Q8_32 activation quantizer for DS4.1 IQ1_M routed experts (both uniform-K Gate/Up and
// variable-inter 512/768/1024 Down activations). Quantizes once per step into scratch.
// Grid: x = n_rows, block = 256 (4 waves). Zero LDS, zero atomics, <= 28 VGPRs.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"

using namespace vegajet::ds41_iq1m_abi;

namespace {

template <typename T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_global(uint64_t p) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(p);
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ int warp_sum8(int v) {
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

} // namespace

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_act_quant(IqActQuantArgs a) {
    if (a.abi != kAbiMagic) return;
    const uint32_t row = blockIdx.x;
    if (row >= a.n_rows) return;

    uint32_t k = a.k_uniform;
    if (a.slots_ptr != 0ull) {
        const auto* slots = as_global<const IqSlotDesc>(a.slots_ptr);
        k = slots[row].inter;
    }
    if (k == 0u || (k & 31u) != 0u) return;

    const auto* __restrict__ src =
        as_global<const float>(a.src_f32) + static_cast<uint64_t>(row) * a.src_stride_elems;
    auto* __restrict__ dst_q =
        as_global<int8_t>(a.dst_q) + static_cast<uint64_t>(row) * a.q_stride_bytes;
    auto* __restrict__ dst_s =
        as_global<float>(a.dst_s) + static_cast<uint64_t>(row) * a.s_stride_elems;
    auto* __restrict__ dst_sum8 =
        as_global<int16_t>(a.dst_sum8) + static_cast<uint64_t>(row) * a.sum8_stride_elems;

    // 256 threads = 8 sub-blocks of 32 floats per iteration (1 lane per float).
    const uint32_t tid = threadIdx.x;
    const uint32_t lane32 = tid & 31u;
    const uint32_t sb_local = tid >> 5;
    const uint32_t n_sb = k >> 5;

    for (uint32_t sb = sb_local; sb < n_sb; sb += 8u) {
        const uint32_t idx = (sb << 5) | lane32;
        const float x = src[idx];
        const float amax = warp_max32(fabsf(x));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float sc = amax * (1.0f / 127.0f);
        float qf = rintf(x * inv);
        qf = fminf(127.0f, fmaxf(-127.0f, qf));
        const int qi = static_cast<int>(qf);
        dst_q[idx] = static_cast<int8_t>(qi);
        if (lane32 == 0u) {
            dst_s[sb] = sc;
        }
        const int s8 = warp_sum8(qi);
        if ((lane32 & 7u) == 0u) {
            dst_sum8[(sb << 2) | (lane32 >> 3)] = static_cast<int16_t>(s8);
        }
    }
}
