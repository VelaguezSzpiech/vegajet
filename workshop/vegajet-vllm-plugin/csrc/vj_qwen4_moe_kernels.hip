// SPDX-License-Identifier: AGPL-3.0-only
// Derived from VegaJet donor commit 2446c10989b61205bc43c609a11c6b3b9a5a22f5
// (ops/kernels/vj_qwen4exp.hip).
// Optimized gfx906 routed-MoE K-quant (Q4_K=12, Q5_K=13, Q6_K=14) kernels for vLLM plugin:
// - Precomputed Q8 half-sums (sum0, sum1) packed with float scale d (halves sdot4 count)
// - Aligned 128-bit uint4 vector loads for Q4_K/Q5_K and 16-bit loads for Q6_K
// - Sub-warp G=32 for W13 (D=2048) and G=8 for W2 (inter=256)
// - Low-VGPR streaming (<= 40 VGPRs, 0 spills, 0 private, 0 LDS)
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_qwen4_moe_abi.h"

namespace {

__device__ __forceinline__ float half_at(const uint8_t* p) {
    uint16_t b = *reinterpret_cast<const uint16_t*>(p);
    _Float16 h;
    __builtin_memcpy(&h, &b, 2);
    return static_cast<float>(h);
}

__device__ __forceinline__ float load_elem(const void* base, uint64_t idx, uint32_t dtype) {
    if (dtype == VJ_DTYPE_F16) {
        const uint16_t bits = reinterpret_cast<const uint16_t*>(base)[idx];
        _Float16 h;
        __builtin_memcpy(&h, &bits, 2);
        return static_cast<float>(h);
    } else if (dtype == VJ_DTYPE_BF16) {
        const uint32_t bits = uint32_t(reinterpret_cast<const uint16_t*>(base)[idx]) << 16;
        return __uint_as_float(bits);
    }
    return reinterpret_cast<const float*>(base)[idx];
}

__device__ __forceinline__ void store_elem(void* base, uint64_t idx, float v, uint32_t dtype) {
    if (dtype == VJ_DTYPE_F16) {
        _Float16 h = static_cast<_Float16>(v);
        uint16_t bits;
        __builtin_memcpy(&bits, &h, 2);
        reinterpret_cast<uint16_t*>(base)[idx] = bits;
    } else if (dtype == VJ_DTYPE_BF16) {
        uint32_t bits = __float_as_uint(v);
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        reinterpret_cast<uint16_t*>(base)[idx] = static_cast<uint16_t>(bits >> 16);
    } else {
        reinterpret_cast<float*>(base)[idx] = v;
    }
}

__device__ __forceinline__ uint32_t u32_from_u16(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
}

__device__ __forceinline__ int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}

__device__ __forceinline__ void scale_min_k4(uint32_t j, const uint8_t* q, uint32_t& sc, uint32_t& m) {
    if (j < 4u) {
        sc = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <uint32_t TY>
__device__ __forceinline__ float kq_sub(
    const uint8_t* row, uint32_t sb, const int8_t* __restrict__ xq_sb,
    float xs, int32_t xsum0, int32_t xsum1) {
    const uint4* xv = reinterpret_cast<const uint4*>(xq_sb);
    if constexpr (TY == VJ_GGML_Q6_K) {
        const uint32_t sbk = sb >> 3, sub = sb & 7u;
        const uint8_t* b = row + uint64_t(sbk) * 210u;
        const uint32_t h = sub >> 2, kk = sub & 3u;
        const uint8_t* ql = b + 64u * h + (kk & 1u) * 32u;
        const uint8_t* qh = b + 128u + 32u * h;
        const uint32_t nsh = (kk >= 2u) ? 4u : 0u, hsh = 2u * kk;
        int32_t s0 = 0, s1 = 0;
        {
            const uint4 x0 = xv[0];
            s0 = sdot4(((u32_from_u16(ql + 0) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 0) >> hsh) & 0x03030303u) << 4), x0.x, s0);
            s0 = sdot4(((u32_from_u16(ql + 4) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 4) >> hsh) & 0x03030303u) << 4), x0.y, s0);
            s0 = sdot4(((u32_from_u16(ql + 8) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 8) >> hsh) & 0x03030303u) << 4), x0.z, s0);
            s0 = sdot4(((u32_from_u16(ql + 12) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 12) >> hsh) & 0x03030303u) << 4), x0.w, s0);
        }
        {
            const uint4 x1 = xv[1];
            s1 = sdot4(((u32_from_u16(ql + 16) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 16) >> hsh) & 0x03030303u) << 4), x1.x, s1);
            s1 = sdot4(((u32_from_u16(ql + 20) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 20) >> hsh) & 0x03030303u) << 4), x1.y, s1);
            s1 = sdot4(((u32_from_u16(ql + 24) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 24) >> hsh) & 0x03030303u) << 4), x1.z, s1);
            s1 = sdot4(((u32_from_u16(ql + 28) >> nsh) & 0x0F0F0F0Fu) | (((u32_from_u16(qh + 28) >> hsh) & 0x03030303u) << 4), x1.w, s1);
        }
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u + 8u * h + 2u * kk);
        return half_at(b + 208u) * xs * (float(sc[0]) * float(s0 - 32 * xsum0) + float(sc[1]) * float(s1 - 32 * xsum1));
    } else if constexpr (TY == VJ_GGML_Q4_K) {
        const uint32_t sbk = sb >> 3, sub = sb & 7u;
        const uint8_t* b = row + uint64_t(sbk) * 144u;
        uint32_t sc, m;
        scale_min_k4(sub, b + 4u, sc, m);
        const uint4* qv = reinterpret_cast<const uint4*>(b + 16u + 32u * (sub >> 1));
        const uint32_t nsh = (sub & 1u) * 4u;
        int32_t acc = 0;
        {
            const uint4 q0 = qv[0];
            const uint4 x0 = xv[0];
            acc = sdot4((q0.x >> nsh) & 0x0F0F0F0Fu, x0.x, acc);
            acc = sdot4((q0.y >> nsh) & 0x0F0F0F0Fu, x0.y, acc);
            acc = sdot4((q0.z >> nsh) & 0x0F0F0F0Fu, x0.z, acc);
            acc = sdot4((q0.w >> nsh) & 0x0F0F0F0Fu, x0.w, acc);
        }
        {
            const uint4 q1 = qv[1];
            const uint4 x1 = xv[1];
            acc = sdot4((q1.x >> nsh) & 0x0F0F0F0Fu, x1.x, acc);
            acc = sdot4((q1.y >> nsh) & 0x0F0F0F0Fu, x1.y, acc);
            acc = sdot4((q1.z >> nsh) & 0x0F0F0F0Fu, x1.z, acc);
            acc = sdot4((q1.w >> nsh) & 0x0F0F0F0Fu, x1.w, acc);
        }
        return xs * (half_at(b) * float(sc) * float(acc) - half_at(b + 2u) * float(m) * float(xsum0 + xsum1));
    } else {  // Q5_K
        const uint32_t sbk = sb >> 3, sub = sb & 7u;
        const uint8_t* b = row + uint64_t(sbk) * 176u;
        uint32_t sc, m;
        scale_min_k4(sub, b + 4u, sc, m);
        const uint4* qhv = reinterpret_cast<const uint4*>(b + 16u);
        const uint4* qsv = reinterpret_cast<const uint4*>(b + 48u + 32u * (sub >> 1));
        const uint32_t nsh = (sub & 1u) * 4u;
        int32_t acc = 0;
        {
            const uint4 h0 = qhv[0];
            const uint4 q0 = qsv[0];
            const uint4 x0 = xv[0];
            acc = sdot4(((q0.x >> nsh) & 0x0F0F0F0Fu) | (((h0.x >> sub) & 0x01010101u) << 4), x0.x, acc);
            acc = sdot4(((q0.y >> nsh) & 0x0F0F0F0Fu) | (((h0.y >> sub) & 0x01010101u) << 4), x0.y, acc);
            acc = sdot4(((q0.z >> nsh) & 0x0F0F0F0Fu) | (((h0.z >> sub) & 0x01010101u) << 4), x0.z, acc);
            acc = sdot4(((q0.w >> nsh) & 0x0F0F0F0Fu) | (((h0.w >> sub) & 0x01010101u) << 4), x0.w, acc);
        }
        {
            const uint4 h1 = qhv[1];
            const uint4 q1 = qsv[1];
            const uint4 x1 = xv[1];
            acc = sdot4(((q1.x >> nsh) & 0x0F0F0F0Fu) | (((h1.x >> sub) & 0x01010101u) << 4), x1.x, acc);
            acc = sdot4(((q1.y >> nsh) & 0x0F0F0F0Fu) | (((h1.y >> sub) & 0x01010101u) << 4), x1.y, acc);
            acc = sdot4(((q1.z >> nsh) & 0x0F0F0F0Fu) | (((h1.z >> sub) & 0x01010101u) << 4), x1.z, acc);
            acc = sdot4(((q1.w >> nsh) & 0x0F0F0F0Fu) | (((h1.w >> sub) & 0x01010101u) << 4), x1.w, acc);
        }
        return xs * (half_at(b) * float(sc) * float(acc) - half_at(b + 2u) * float(m) * float(xsum0 + xsum1));
    }
}

template <uint32_t TY>
__device__ __forceinline__ void gemv_kq_impl(const VjGemvKqKA& k) {
    const uint32_t nsb = k.cols >> 5;
    const uint32_t G = nsb >= 32u ? 32u : (nsb >= 16u ? 16u : 8u);
    const uint32_t rpw = 64u / G;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t row = (blockIdx.x * 4u + (threadIdx.x >> 6)) * rpw + lane / G;
    if (row >= k.rows) return;
    const uint32_t lr = lane & (G - 1u);
    const uint32_t slot = blockIdx.y;

    const int32_t eid = reinterpret_cast<const int32_t*>(k.ids)[slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= k.num_experts) {
        if (lr == 0u) {
            reinterpret_cast<float*>(k.y)[uint64_t(slot) * k.y_stride + row] = 0.0f;
        }
        return;
    }

    constexpr uint32_t kBlkBytes = (TY == VJ_GGML_Q4_K) ? 144u : ((TY == VJ_GGML_Q5_K) ? 176u : 210u);
    const uint32_t rb = (k.cols / 256u) * kBlkBytes;
    const uint64_t base_row = uint64_t(eid) * k.rows;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(k.wq) + (base_row + row) * uint64_t(rb);
    const uint32_t xslot = k.x_group ? (slot / k.x_group) : slot;
    const int8_t* xq = reinterpret_cast<const int8_t*>(k.xq) + uint64_t(xslot) * k.xq_stride;
    const uint2* xds = reinterpret_cast<const uint2*>(k.xds) + uint64_t(xslot) * k.xds_stride;

    float a = 0.0f;
    for (uint32_t sb = lr; sb < nsb; sb += G) {
        const uint2 ds = xds[sb];
        a += kq_sub<TY>(rowp, sb, xq + sb * 32u, __uint_as_float(ds.x),
                        static_cast<int16_t>(ds.y & 0xFFFFu), static_cast<int16_t>(ds.y >> 16));
    }
    for (uint32_t o = G >> 1; o > 0u; o >>= 1) {
        a += __shfl_xor(a, int(o), 64);
    }
    if (lr == 0u) {
        reinterpret_cast<float*>(k.y)[uint64_t(slot) * k.y_stride + row] = a;
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256) void vj_q4x_quant_q8_any(VjQuantQ8KA k) {
    const uint32_t r = blockIdx.y;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (r >= k.rows) return;
    const float v = i < k.K ? load_elem(reinterpret_cast<const void*>(k.x), uint64_t(r) * k.x_stride + i, k.dtype) : 0.0f;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float dd = amax / 127.0f;
    const int8_t q = (i < k.K && amax != 0.0f) ? static_cast<int8_t>(roundf(v / dd)) : int8_t(0);
    if (i < k.K) {
        reinterpret_cast<int8_t*>(k.q)[uint64_t(r) * k.q_stride + i] = q;
    }
    int32_t half_sum = static_cast<int32_t>(q);
    for (int o = 8; o > 0; o >>= 1) half_sum += __shfl_xor(half_sum, o, 16);
    const int32_t sum1 = __shfl(half_sum, (threadIdx.x & 31u) + 16, 32);
    if (i < k.K && (i & 31u) == 0u) {
        const _Float16 dh = static_cast<_Float16>(dd);
        const float df = static_cast<float>(dh);
        const uint32_t packed = (uint32_t(uint16_t(int16_t(half_sum)))) | (uint32_t(uint16_t(int16_t(sum1))) << 16);
        reinterpret_cast<uint2*>(k.ds)[uint64_t(r) * k.ds_stride + (i >> 5)] =
            make_uint2(__float_as_uint(df), packed);
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q4k(VjGemvKqKA k) { gemv_kq_impl<VJ_GGML_Q4_K>(k); }
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q5k(VjGemvKqKA k) { gemv_kq_impl<VJ_GGML_Q5_K>(k); }
extern "C" __global__ __launch_bounds__(256) void vj_q4x_gemv_q6k(VjGemvKqKA k) { gemv_kq_impl<VJ_GGML_Q6_K>(k); }

extern "C" __global__ __launch_bounds__(256) void vj_q4x_silu_mul_quant_q8(VjSiluMulQuantQ8KA k) {
    const uint32_t s = blockIdx.y;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (s >= k.slots) return;
    float v = 0.0f;
    if (i < k.inter) {
        const float* row = reinterpret_cast<const float*>(k.gate_up) + uint64_t(s) * k.in_stride;
        if (k.dtype == VJ_DTYPE_F16) {
            const _Float16 gh = static_cast<_Float16>(row[i]);
            const _Float16 uh = static_cast<_Float16>(row[k.inter + i]);
            const float g = static_cast<float>(gh);
            const _Float16 sg = static_cast<_Float16>(g / (1.0f + expf(-g)));
            v = static_cast<float>(static_cast<_Float16>(sg * uh));
        } else {
            const float g = row[i];
            const float u = row[k.inter + i];
            v = (g / (1.0f + expf(-g))) * u;
        }
    }
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float dd = amax / 127.0f;
    const int8_t q = (i < k.inter && amax != 0.0f) ? static_cast<int8_t>(roundf(v / dd)) : int8_t(0);
    if (i < k.inter) {
        reinterpret_cast<int8_t*>(k.q)[uint64_t(s) * k.q_stride + i] = q;
    }
    int32_t half_sum = static_cast<int32_t>(q);
    for (int o = 8; o > 0; o >>= 1) half_sum += __shfl_xor(half_sum, o, 16);
    const int32_t sum1 = __shfl(half_sum, (threadIdx.x & 31u) + 16, 32);
    if (i < k.inter && (i & 31u) == 0u) {
        const _Float16 dh = static_cast<_Float16>(dd);
        const float df = static_cast<float>(dh);
        const uint32_t packed = (uint32_t(uint16_t(int16_t(half_sum)))) | (uint32_t(uint16_t(int16_t(sum1))) << 16);
        reinterpret_cast<uint2*>(k.ds)[uint64_t(s) * k.ds_stride + (i >> 5)] =
            make_uint2(__float_as_uint(df), packed);
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4x_moe_weighted_sum(VjWeightedSumKA k) {
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (m >= k.M || d >= k.D) return;
    const float* down = reinterpret_cast<const float*>(k.down);
    const float* w = reinterpret_cast<const float*>(k.weights) + uint64_t(m) * k.top_k;
    float acc = 0.0f;
    for (uint32_t e = 0; e < k.top_k; ++e) {
        acc = fmaf(down[(uint64_t(m) * k.top_k + e) * k.D + d], w[e], acc);
    }
    store_elem(reinterpret_cast<void*>(k.out), uint64_t(m) * k.D + d, acc, k.dtype);
}
