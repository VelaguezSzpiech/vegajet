// SPDX-License-Identifier: AGPL-3.0-only
// Persistent 81-dispatch multi-token verify super-kernels (M = 1..12) for gfx906.
// Executes the exact same block partition as vj_universal_vm.hip (GdnBlock, AttnBlock, FfnBlock)
// with 1 doorbell per verify step, streaming dense & deduplicated routed-MoE weights ONCE across M tokens,
// and saving LumoTree post-m recurrent snapshots directly in-kernel (zero rollback replay).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_router.hpp"
#include "ops/kernels/vj_vm_kvstore.hpp"
#include "ops/kernels/vj_vm_ar.hpp"

namespace {
using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxM = 12;

struct alignas(16) VerifyOpMeta {
    uint64_t snap_va;       // LumoTree snapshot base VA (GdnConv/GdnDelta/PleConv); 0 = none
    uint32_t stride_elems;  // per-token element stride of strided input (0 = default)
    uint32_t pad;
};

__device__ __forceinline__ void unknown(uint32_t* status, uint32_t tid) {
    if (tid == 0u && status) atomicOr(status, 1u);
}

__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ uint32_t s4x4_to_s8x4(uint32_t nib4) {
    const uint32_t lo = nib4 & 0x0F0F0F0Fu;
    const uint32_t s = lo & 0x08080808u;
    return lo | (((s << 4) - s) << 1);
}
__device__ __forceinline__ uint4 perm_x16_for_w4(uint4 x) {
    return make_uint4(
        __builtin_amdgcn_perm(x.y, x.x, 0x06040200u),
        __builtin_amdgcn_perm(x.y, x.x, 0x07050301u),
        __builtin_amdgcn_perm(x.w, x.z, 0x06040200u),
        __builtin_amdgcn_perm(x.w, x.z, 0x07050301u));
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
template <int P> __device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
__device__ __forceinline__ float warp32_sum(float x) {
    x += swz32<0x401F>(x); x += swz32<0x201F>(x);
    x += swz32<0x101F>(x); x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x)); x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x)); x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
    return x;
}
__device__ __forceinline__ uint4 load_u32x4(const void* p, bool stream) {
    if (stream) {
        using v4 = uint32_t __attribute__((ext_vector_type(4)));
        const v4 v = __builtin_nontemporal_load(reinterpret_cast<const v4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ bool grid_barrier(uint32_t* bar, uint32_t n_wgs, uint32_t sense_flags, uint32_t* status) {
    const bool flush_l1 = (sense_flags & 0x80000000u) != 0u;
    const uint32_t sense = sense_flags & 0x7fffffffu;
    __syncthreads();
    __shared__ uint32_t timed_out;
    if (threadIdx.x == 0u) {
        timed_out = 0u;
        __threadfence();
        const uint32_t arrived = atomicAdd(&bar[0], 1u) + 1u;
        if (arrived == n_wgs) {
            __atomic_store_n(&bar[0], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&bar[16], sense, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
            while (__atomic_load_n(&bar[16], __ATOMIC_ACQUIRE) != sense) {
                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0) >= kSpinTimeoutTicks) {
                    timed_out = 1u;
                    if (status) atomicOr(status, 2u);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    if (flush_l1) asm volatile("buffer_wbinvl1" ::: "memory");
    return timed_out == 0u;
}

__device__ __forceinline__ bool barrier_op(const VjVmOpDesc& op, uint32_t sense_override, uint32_t* status) {
    if (op.ptr0 == 0u) { __syncthreads(); return true; }
    const uint32_t sf = (op.aux0 & 0x80000000u) | (sense_override ? sense_override : (op.aux0 & 0x7fffffffu));
    return !grid_barrier(reinterpret_cast<uint32_t*>(op.ptr0), gridDim.x, sf, status);
}

template <bool Sub4>
__device__ __forceinline__ void quant_block_t(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                              int8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    if constexpr (Sub4) {
        const float d = mx / 7.0f;
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int32_t c = (col < cols) ? static_cast<int32_t>(__float2int_rn(v * inv)) : 0;
        c = max(-7, min(7, c));
        const int32_t sum = static_cast<int32_t>(warp32_sum(static_cast<float>(c)));
        const uint32_t nib = static_cast<uint32_t>(c) & 0xfu;
        const uint32_t hi = __shfl_down(nib, 1, 32);
        if ((sub & 1u) == 0u) {
            reinterpret_cast<uint8_t*>(q)[blk * 16u + (sub >> 1)] = static_cast<uint8_t>(nib | (hi << 4));
        }
        if (sub == 0u) { sc[blk * 2u] = d; sc[blk * 2u + 1u] = d * static_cast<float>(sum); }
    } else {
        const float d = mx / 127.0f;
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int32_t c = (col < cols) ? static_cast<int32_t>(__float2int_rn(v * inv)) : 0;
        c = max(-127, min(127, c));
        if (col < cols) q[col] = static_cast<int8_t>(c);
        if (sub == 0u) sc[blk] = d;
    }
}
__device__ __attribute__((noinline)) void quant_block(bool sub4, uint32_t blk, uint32_t col, uint32_t cols, float v,
                                                      int8_t* q, float* sc, uint32_t sub) {
    if (sub4) quant_block_t<true>(blk, col, cols, v, q, sc, sub);
    else quant_block_t<false>(blk, col, cols, v, q, sc, sub);
}

__device__ __forceinline__ void ar_tiles_op(const VjVmOpDesc& op, uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t* status) {
    const auto& d = *reinterpret_cast<const vegajet::vmar::ArTileDesc*>(op.ptr0);
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    for (uint32_t t = wg; t < tiles; t += nwg) {
        vegajet::vmar::ar_push_tile(d, t, tid, kThreads);
        __syncthreads();
        if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
    }
    __shared__ uint32_t ar_ok;
    for (uint32_t t = wg; t < tiles; t += nwg) {
        if (tid == 0u) ar_ok = vegajet::vmar::ar_wait_tile(d, t, status) ? 1u : 0u;
        __syncthreads();
        if (!ar_ok) { if (tid == 0u && status) atomicOr(status, 2u); return; }
        vegajet::vmar::ar_reduce_tile(d, t, tid, kThreads);
        __syncthreads();
    }
}

// Common ops across all 3 block kernels
__device__ __forceinline__ bool common_verify_op(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M,
                                 uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t* status) {
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if (op.opcode == ArTile) {
        ar_tiles_op(op, wg, nwg, tid, status);
        return true;
    }
    if (op.opcode == ArResRmsQ8) {
        __shared__ float s_sum[4];
        const auto* x_all = reinterpret_cast<const float*>(op.ptr0);
        auto* res_all = reinterpret_cast<float*>(op.ptr1);
        const auto* w = reinterpret_cast<const float*>(op.ptr2);
        auto* q_all = reinterpret_cast<int8_t*>(op.ptr3);
        auto* sc_all = reinterpret_cast<float*>(op.ptr4);
        const uint32_t cols = op.cols, nb = (cols + 31u) >> 5;
        const bool s4 = (op.flags & Sub4Activation) != 0u;
        const uint32_t lane = tid & 63u, wave = tid >> 6;
        for (uint32_t m = wg; m < M; m += nwg) {
            const float* x = x_all + static_cast<uint64_t>(m) * cols;
            float* res = res_all + static_cast<uint64_t>(m) * cols;
            float ss = 0.0f;
            for (uint32_t i = tid; i < cols; i += kThreads) {
                const float r = res[i] + x[i];
                res[i] = r;
                ss = fmaf(r, r, ss);
            }
            ss = wave_sum(ss);
            if (lane == 0u) s_sum[wave] = ss;
            __syncthreads();
            const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(cols) + op.eps);
            int8_t* q = q_all + static_cast<uint64_t>(m) * (s4 ? nb * 16u : cols);
            float* sc = sc_all + static_cast<uint64_t>(m) * nb * (s4 ? 2u : 1u);
            for (uint32_t blk = hw; blk < nb; blk += 8u) {
                const uint32_t c = blk * 32u + sub;
                const float v = (c < cols) ? (res[c] * inv * (w ? w[c] : 1.0f)) : 0.0f;
                quant_block(s4, blk, c, cols, v, q, sc, sub);
            }
            __syncthreads();
        }
        return true;
    }
    if (op.opcode == RmsF32 || op.opcode == HcNorm) {
        __shared__ float s_sum[4];
        const auto* x_all = reinterpret_cast<const float*>(op.ptr0);
        const auto* w = reinterpret_cast<const float*>(op.ptr1);
        auto* y_all = reinterpret_cast<float*>(op.ptr2);
        const bool fq = (op.flags & CanonicalQ8_1) != 0u;
        auto* q_all = fq ? reinterpret_cast<int8_t*>(op.ptr3) : nullptr;
        auto* sc_all = fq ? reinterpret_cast<float*>(op.ptr4) : nullptr;
        const uint32_t rows = op.rows, cols = op.cols, nb = (cols + 31u) >> 5;
        const bool is_hc = (op.opcode == HcNorm);
        const uint32_t lane = tid & 63u, wave = tid >> 6;
        const uint32_t tot = M * rows;
        for (uint32_t idx = wg; idx < tot; idx += nwg) {
            const uint32_t r = idx % rows;
            const float* x = x_all + static_cast<uint64_t>(idx) * cols;
            const float* wr = is_hc ? (w + static_cast<uint64_t>(r) * cols) : w;
            float* y = y_all ? (y_all + static_cast<uint64_t>(idx) * cols) : nullptr;
            float ss = 0.0f;
            for (uint32_t c = tid; c < cols; c += kThreads) ss = fmaf(x[c], x[c], ss);
            ss = wave_sum(ss);
            if (lane == 0u) s_sum[wave] = ss;
            __syncthreads();
            const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(cols) + op.eps);
            if (fq && q_all && sc_all) {
                int8_t* q = q_all + static_cast<uint64_t>(idx) * cols;
                float* sc = sc_all + static_cast<uint64_t>(idx) * nb;
                for (uint32_t blk = hw; blk < nb; blk += 8u) {
                    const uint32_t c = blk * 32u + sub;
                    const float v = (c < cols) ? (x[c] * inv * (wr ? wr[c] : 1.0f)) : 0.0f;
                    if (y && c < cols) y[c] = v;
                    quant_block_t<false>(blk, c, cols, v, q, sc, sub);
                }
            } else if (y) {
                for (uint32_t c = tid; c < cols; c += kThreads)
                    y[c] = x[c] * inv * (wr ? wr[c] : 1.0f);
            }
            __syncthreads();
        }
        return true;
    }
    if (op.opcode == QuantizeF32) {
        const auto* x_all = reinterpret_cast<const float*>(op.ptr0);
        auto* q_all = reinterpret_cast<int8_t*>(op.ptr1);
        auto* sc_all = reinterpret_cast<float*>(op.ptr2);
        const uint32_t cols = op.cols, nb = (cols + 31u) >> 5;
        const bool s4 = (op.flags & Sub4Activation) != 0u;
        const uint32_t tot = M * nb;
        for (uint32_t bi = wg * 8u + hw; bi < tot; bi += nwg * 8u) {
            const uint32_t m = bi / nb, blk = bi % nb, c = blk * 32u + sub;
            const float v = (c < cols) ? x_all[static_cast<uint64_t>(m) * cols + c] : 0.0f;
            int8_t* q = q_all + static_cast<uint64_t>(m) * (s4 ? nb * 16u : cols);
            float* sc = sc_all + static_cast<uint64_t>(m) * nb * (s4 ? 2u : 1u);
            quant_block(s4, blk, c, cols, v, q, sc, sub);
        }
        return true;
    }
    if (op.opcode == HcActScale) {
        const auto* a = reinterpret_cast<const float*>(op.ptr0);
        auto* out0 = reinterpret_cast<float*>(op.ptr1);
        auto* out1 = reinterpret_cast<int8_t*>(op.ptr2);
        auto* out2 = reinterpret_cast<float*>(op.ptr3);
        const uint32_t p0 = op.cols, p1 = op.aux0;
        const uint32_t p2 = meta.stride_elems ? meta.stride_elems : p0;
        const uint32_t nb = (p0 + 31u) >> 5, tot = M * nb;
        const bool fq = (op.flags & CanonicalQ8_1) != 0u;
        for (uint32_t bi = wg * 8u + hw; bi < tot; bi += nwg * 8u) {
            const uint32_t m = bi / nb, blk = bi % nb, col = blk * 32u + sub;
            const float v = (col < p0) ? vmm::hc_act_scale(a[static_cast<uint64_t>(m) * p2 + col], p1) : 0.0f;
            if (out0 && col < p0) out0[static_cast<uint64_t>(m) * p0 + col] = v;
            if (fq) quant_block_t<false>(blk, col, p0, v, out1 + static_cast<uint64_t>(m) * p0,
                                out2 + static_cast<uint64_t>(m) * nb, sub);
        }
        return true;
    }
    if (op.opcode == HcReduce) {
        const auto* a = reinterpret_cast<const float*>(op.ptr0);
        const auto* b = reinterpret_cast<const float*>(op.ptr1);
        auto* out0 = reinterpret_cast<float*>(op.ptr2);
        auto* out1 = reinterpret_cast<int8_t*>(op.ptr3);
        auto* out2 = reinterpret_cast<float*>(op.ptr4);
        const uint32_t p0 = op.rows, p1 = op.cols, nb = (p1 + 31u) >> 5, tot = M * nb;
        const bool fq = (op.flags & CanonicalQ8_1) != 0u;
        for (uint32_t bi = wg * 8u + hw; bi < tot; bi += nwg * 8u) {
            const uint32_t m = bi / nb, blk = bi % nb, col = blk * 32u + sub;
            const float* xm = a + static_cast<uint64_t>(m) * p0 * p1;
            const float* gm = b + static_cast<uint64_t>(m) * p0 * p1;
            const float v = (col < p1) ? vmm::hc_gated_mean(xm, gm, p0, p1, col) : 0.0f;
            if (out0 && col < p1) out0[static_cast<uint64_t>(m) * p1 + col] = v;
            if (fq) quant_block_t<false>(blk, col, p1, v, out1 + static_cast<uint64_t>(m) * p1,
                                out2 + static_cast<uint64_t>(m) * nb, sub);
        }
        return true;
    }
    if (op.opcode == HcPost) {
        auto* hc = reinterpret_cast<float*>(op.ptr0);
        const auto* blk_out = reinterpret_cast<const float*>(op.ptr1);
        const auto* inj = reinterpret_cast<const float*>(op.ptr2);
        const uint32_t p0 = op.rows, p1 = op.cols;
        const uint32_t p2 = meta.stride_elems ? meta.stride_elems : p0;
        const uint32_t tot = M * p0 * p1;
        for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
            const uint32_t m = i / (p0 * p1), rem = i % (p0 * p1);
            const uint32_t ch = rem / p1, col = rem % p1;
            const float w = vmm::hc_post_weight_gated(inj + static_cast<uint64_t>(m) * p2, p0, ch);
            hc[i] = fmaf(blk_out[static_cast<uint64_t>(m) * p1 + col], w, hc[i]);
        }
        return true;
    }
    return false;
}

// Dense Q8 GEMV streaming W in 4-token tiles across M tokens (M <= 12)
__device__ __forceinline__ void verify_gemv_q8_dense(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* w = reinterpret_cast<const int8_t*>(op.ptr0);
    const auto* wd = reinterpret_cast<const uint16_t*>(op.ptr1);
    const auto* x = reinterpret_cast<const int8_t*>(op.ptr2);
    const auto* xd = reinterpret_cast<const float*>(op.ptr3);
    auto* y = reinterpret_cast<float*>(op.ptr4);
    const uint32_t cols = op.cols, rows = op.rows;
    const uint32_t ns = (cols + 31u) >> 5, n16 = cols >> 4;
    const bool stream = ((op.flags & (NonTemporalWeights | DynamicCacheBypass)) != 0u) && (M <= 4u);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        const uint16_t* wdr = wd + static_cast<uint64_t>(r) * ns;
#if VJ_DENSE_W4
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + static_cast<uint64_t>(r) * (cols >> 3);
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t b = sub; b < ns; b += 32u) {
                const uint4 wv = load_u32x4(wr + (b << 2), stream);
                const float ws = f16(wdr[b]);
                const uint32_t u0 = s4x4_to_s8x4(wv.x), u1 = s4x4_to_s8x4(wv.x >> 4);
                const uint32_t u2 = s4x4_to_s8x4(wv.y), u3 = s4x4_to_s8x4(wv.y >> 4);
                const uint32_t u4 = s4x4_to_s8x4(wv.z), u5 = s4x4_to_s8x4(wv.z >> 4);
                const uint32_t u6 = s4x4_to_s8x4(wv.w), u7 = s4x4_to_s8x4(wv.w >> 4);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m) * cols + (b << 5));
                    const uint4 x1 = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m) * cols + (b << 5) + 16u);
                    const uint4 xa = perm_x16_for_w4(x0), xb = perm_x16_for_w4(x1);
                    int32_t d = dot4(u0, xa.x); d = dot4(u1, xa.y, d); d = dot4(u2, xa.z, d); d = dot4(u3, xa.w, d);
                    d = dot4(u4, xb.x, d); d = dot4(u5, xb.y, d); d = dot4(u6, xb.z, d); d = dot4(u7, xb.w, d);
                    const float prod = static_cast<float>(d) * (ws * xd[static_cast<uint64_t>(m) * ns + b]);
                    if (dm == 0u) a0 += prod;
                    else if (dm == 1u) a1 += prod;
                    else if (dm == 2u) a2 += prod;
                    else a3 += prod;
                }
            }
#else
        const int8_t* wr = w + static_cast<uint64_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t t = sub; t < n16; t += 32u) {
                const uint4 wv = load_u32x4(wr + (t << 4), stream);
                const uint32_t b = t >> 1;
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m) * cols + (t << 4));
                    int32_t d = dot4(wv.x, xv.x); d = dot4(wv.y, xv.y, d); d = dot4(wv.z, xv.z, d); d = dot4(wv.w, xv.w, d);
                    const float prod = static_cast<float>(d) * (ws * xd[static_cast<uint64_t>(m) * ns + b]);
                    if (dm == 0u) a0 += prod;
                    else if (dm == 1u) a1 += prod;
                    else if (dm == 2u) a2 += prod;
                    else a3 += prod;
                }
            }
#endif
            for (uint32_t dm = 0u; dm < bm; ++dm) {
                float av = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                av = warp32_sum(av);
                if (sub == 0u) y[static_cast<uint64_t>(m0 + dm) * rows + r] = av;
            }
        }
    }
}

__device__ __forceinline__ void verify_gemv_f32(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* w = reinterpret_cast<const float*>(op.ptr0);
    const auto* x = reinterpret_cast<const float*>(op.ptr1);
    auto* y = reinterpret_cast<float*>(op.ptr2);
    const auto* bias = reinterpret_cast<const float*>(op.ptr3);
    const uint32_t cols = op.cols, rows = op.rows;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        const float* wr = w + static_cast<uint64_t>(r) * cols;
        const float bv = bias ? bias[r] : 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x + static_cast<uint64_t>(m) * cols;
            float a = 0.0f;
            for (uint32_t c = sub; c < cols; c += 32u) a = fmaf(wr[c], xm[c], a);
            a = warp32_sum(a) + bv;
            if (sub == 0u) y[static_cast<uint64_t>(m) * rows + r] = a;
        }
    }
}

__device__ __forceinline__ void verify_gated_norm(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M,
                                  uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* a = reinterpret_cast<const float*>(op.ptr0);
    const auto* b = reinterpret_cast<const float*>(op.ptr1);
    const auto* c_in = reinterpret_cast<const float*>(op.ptr2);
    auto* out0 = reinterpret_cast<float*>(op.ptr3);
    auto* out1 = reinterpret_cast<int8_t*>(op.ptr3);
    auto* out2 = reinterpret_cast<float*>(op.ptr4);
    const uint32_t p0 = op.rows, p1 = op.cols;
    const uint32_t p2 = meta.stride_elems ? meta.stride_elems : (p0 * p1);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const bool silu = (op.flags & SiluGate) != 0u;
    if (op.flags & GateOnly) {
        const uint32_t tot = p0 * p1, tnb = (tot + 31u) >> 5;
        const uint32_t total_b = M * tnb;
        const bool fq = (op.flags & CanonicalQ8_1) != 0u;
        for (uint32_t bi = wg * 8u + hw; bi < total_b; bi += nwg * 8u) {
            const uint32_t m = bi / tnb, blk = bi % tnb, col = blk * 32u + sub;
            float v = 0.0f;
            if (col < tot) {
                const float g = c_in[static_cast<uint64_t>(m) * p2 + col];
                v = a[static_cast<uint64_t>(m) * tot + col] * (silu ? (g / (1.0f + __expf(-g))) : (1.0f / (1.0f + __expf(-g))));
            }
            if (fq) quant_block_t<false>(blk, col, tot, v, out1 + static_cast<uint64_t>(m) * tot,
                                out2 + static_cast<uint64_t>(m) * tnb, sub);
            else if (col < tot) out0[static_cast<uint64_t>(m) * tot + col] = v;
        }
        return;
    }
    __shared__ float s_sum[4];
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t tot_rows = M * p0;
    const uint32_t nb = (p1 + 31u) >> 5;
    const bool fq = (op.flags & CanonicalQ8_1) != 0u;
    for (uint32_t idx = wg; idx < tot_rows; idx += nwg) {
        const uint32_t m = idx / p0, r = idx % p0;
        const float* xr = a + static_cast<uint64_t>(idx) * p1;
        const float* zr = c_in + static_cast<uint64_t>(m) * p2 + static_cast<uint64_t>(r) * p1;
        float ss = 0.0f;
        for (uint32_t c = tid; c < p1; c += kThreads) ss = fmaf(xr[c], xr[c], ss);
        ss = wave_sum(ss);
        if (lane == 0u) s_sum[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(p1) + op.eps);
        if (fq) {
            int8_t* qr = out1 + static_cast<uint64_t>(idx) * p1;
            float* sr = out2 + static_cast<uint64_t>(idx) * nb;
            for (uint32_t blk = hw; blk < nb; blk += 8u) {
                const uint32_t c = blk * 32u + sub;
                float v = 0.0f;
                if (c < p1) {
                    const float g = zr[c];
                    const float act = silu ? (g / (1.0f + __expf(-g))) : (1.0f / (1.0f + __expf(-g)));
                    v = b ? (xr[c] * inv * b[c] * act) : (xr[c] * act);
                }
                quant_block_t<false>(blk, c, p1, v, qr, sr, sub);
                if (!b && sub == 0u) sr[blk] *= inv;
            }
        } else {
            float* yr = out0 + static_cast<uint64_t>(idx) * p1;
            for (uint32_t c = tid; c < p1; c += kThreads) {
                const float g = zr[c];
                const float act = silu ? (g / (1.0f + __expf(-g))) : (1.0f / (1.0f + __expf(-g)));
                yr[c] = xr[c] * inv * (b ? b[c] : 1.0f) * act;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t v_tree_parent(uint32_t tk, uint32_t m) {
    const uint32_t p0 = m - 1u;
    const uint32_t p2 = (m <= 2u) ? 0u : (m - 2u);
    const uint32_t p3 = p0 >> 1;
    return (tk == 0u) ? p0 : ((tk == 1u) ? 0u : ((tk == 2u) ? p2 : p3));
}

__device__ __forceinline__ void verify_gdn_conv(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M,
                                uint32_t cfg, uint32_t wg, uint32_t nwg, uint32_t tid,
                                const uint32_t* __restrict__ status) {
    const auto* a = reinterpret_cast<const float*>(op.ptr0);
    const auto* w = reinterpret_cast<const float*>(op.ptr1);
    auto* state = reinterpret_cast<float*>(op.ptr2);
    auto* out = reinterpret_cast<float*>(op.ptr3);
    auto* snap = (cfg & 0x1cu) ? reinterpret_cast<float*>(meta.snap_va) : nullptr;
    const uint32_t ch = op.rows, K = op.cols, K1 = K - 1u;
    const uint32_t in_stride = meta.stride_elems ? meta.stride_elems : ch;
    const uint64_t st_floats = static_cast<uint64_t>(ch) * K1;
    const uint32_t tk = (cfg >> 3) & 3u;
    for (uint32_t c = wg * kThreads + tid; c < ch; c += nwg * kThreads) {
        const float* wc = w + static_cast<uint64_t>(c) * K;
        float* st0 = state + static_cast<uint64_t>(c) * K1;
        for (uint32_t m = 0u; m < M; ++m) {
            float* st = (cfg & 0x20u) ? (st0 + static_cast<uint64_t>(status[1u + m] >> 24) * st_floats) : st0;
            const uint32_t par = v_tree_parent(tk, m);
            const float* src = (tk != 0u && snap && m > 0u && par != m - 1u)
                                   ? (snap + static_cast<uint64_t>(par) * st_floats + static_cast<uint64_t>(c) * K1)
                                   : st;
            const float x = a[static_cast<uint64_t>(m) * in_stride + c];
            float acc = x * wc[K1];
            for (uint32_t k = 0u; k < K1; ++k) acc = fmaf(src[k], wc[k], acc);
            for (uint32_t k = 0u; k + 1u < K1; ++k) st[k] = src[k + 1u];
            if (K1 > 0u) st[K1 - 1u] = x;
            out[static_cast<uint64_t>(m) * ch + c] = acc / (1.0f + __expf(-acc));
            if (snap && (m + 1u) < M && m < (kMaxM - 1u)) {
                float* sn = snap + static_cast<uint64_t>(m) * st_floats + static_cast<uint64_t>(c) * K1;
                for (uint32_t k = 0u; k < K1; ++k) sn[k] = st[k];
            }
        }
    }
}

// GDN recurrence in registers across M tokens (loads & stores state ONCE, saves LumoTree snapshots in-kernel)
__device__ __forceinline__ void verify_gdn_delta(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M,
                                 uint32_t cfg, uint32_t wg, uint32_t nwg, uint32_t tid,
                                 const uint32_t* __restrict__ status) {
    const auto* gp = reinterpret_cast<const GdnDesc*>(op.ptr0);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t tk = (cfg >> 3) & 3u;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t total = gp->nv * gp->dv;
        const uint32_t sid = (cfg & 0x20u) ? (status[1u + m] >> 24) : 0u;
        const uint32_t par = v_tree_parent(tk, m);
        const bool use_par = (tk != 0u && meta.snap_va != 0ull && m > 0u && par != m - 1u);
        for (uint32_t e = wg * 4u + wave; e < total; e += nwg * 4u) {
            const uint32_t dk = gp->dk, dv = gp->dv, nk = gp->nk, nv = gp->nv;
            const uint32_t h = e / dv, kh = h % nk;
            const float* conv = reinterpret_cast<const float*>(gp->conv) +
                                static_cast<uint64_t>(m) * (2u * nk * dk + total);
            const uint32_t a_str = meta.stride_elems ? meta.stride_elems : nv;
            const float gv = __expf(vmm::softplus(reinterpret_cast<const float*>(gp->alpha)[static_cast<uint64_t>(m) * a_str + h] +
                                                  reinterpret_cast<const float*>(gp->dt_bias)[h]) *
                                    reinterpret_cast<const float*>(gp->a)[h]);
            const float bv = vmm::sigmoid(reinterpret_cast<const float*>(gp->beta)[static_cast<uint64_t>(m) * a_str + h]);
            const float* k_ptr = conv + static_cast<uint64_t>(nk + kh) * dk;
            float k0 = (lane < dk) ? k_ptr[lane] : 0.0f;
            float k1 = (lane + 64u < dk) ? k_ptr[lane + 64u] : 0.0f;
            const float k_inv = vmm::l2_inv(wave_sum(fmaf(k0, k0, k1 * k1)), gp->eps);
            k0 *= k_inv; k1 *= k_inv;
            float* s_ptr = reinterpret_cast<float*>(gp->state) + (static_cast<uint64_t>(sid) * total + e) * dk;
            const float* s_in = use_par
                                    ? (reinterpret_cast<const float*>(meta.snap_va) + (static_cast<uint64_t>(par) * total + e) * dk)
                                    : s_ptr;
            float s0 = (lane < dk) ? s_in[lane] * gv : 0.0f;
            float s1 = (lane + 64u < dk) ? s_in[lane + 64u] * gv : 0.0f;
            const float delta = (conv[2ull * nk * dk + e] - wave_sum(fmaf(s0, k0, s1 * k1))) * bv;
            if (lane < dk) { s0 = fmaf(k0, delta, s0); s_ptr[lane] = s0; }
            if (lane + 64u < dk) { s1 = fmaf(k1, delta, s1); s_ptr[lane + 64u] = s1; }
            if ((cfg & 0x1cu) != 0u && meta.snap_va && (m + 1u) < M && m < (kMaxM - 1u)) {
                float* sn = reinterpret_cast<float*>(meta.snap_va) + (static_cast<uint64_t>(m) * total + e) * dk;
                if (lane < dk) sn[lane] = s0;
                if (lane + 64u < dk) sn[lane + 64u] = s1;
            }
            const float* q_ptr = conv + static_cast<uint64_t>(kh) * dk;
            const float q0 = (lane < dk) ? q_ptr[lane] : 0.0f;
            const float q1 = (lane + 64u < dk) ? q_ptr[lane + 64u] : 0.0f;
            const float q_inv = vmm::l2_inv(wave_sum(fmaf(q0, q0, q1 * q1)), gp->eps) * rsqrtf(static_cast<float>(dv));
            const float o = wave_sum(fmaf(s0, q0, s1 * q1)) * q_inv;
            if (lane == 0u) reinterpret_cast<float*>(gp->out)[static_cast<uint64_t>(m) * total + e] = o;
        }
    }
}

__device__ __forceinline__ void verify_ple_gate(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    __shared__ float s_red[12];
    const uint32_t hc = op.rows, d = op.cols, tot = M * hc;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    for (uint32_t idx = wg; idx < tot; idx += nwg) {
        const uint32_t m = idx / hc, c = idx % hc;
        float qk = 0.0f, kk = 0.0f, qq = 0.0f;
        for (uint32_t i = tid; i < d; i += kThreads) {
            const float kv = reinterpret_cast<const float*>(op.ptr0)[idx * d + i];
            const float qv = reinterpret_cast<const float*>(op.ptr1)[idx * d + i];
            kk = fmaf(kv, kv, kk);
            qq = fmaf(qv, qv, qq);
            qk = fmaf(kv * reinterpret_cast<const float*>(op.ptr3)[c * d + i],
                      qv * reinterpret_cast<const float*>(op.ptr3)[(hc + c) * d + i], qk);
        }
        kk = wave_sum(kk); qq = wave_sum(qq); qk = wave_sum(qk);
        if (lane == 0u) { s_red[wave] = kk; s_red[4u + wave] = qq; s_red[8u + wave] = qk; }
        __syncthreads();
        const float inv_k = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(d) + op.eps);
        const float inv_q = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) / static_cast<float>(d) + op.eps);
        const float gate = vmm::ple_gate((s_red[8] + s_red[9] + s_red[10] + s_red[11]) * inv_k * inv_q, d);
        for (uint32_t i = tid; i < d; i += kThreads)
            reinterpret_cast<float*>(op.ptr4)[idx * d + i] = reinterpret_cast<const float*>(op.ptr2)[m * d + i] * gate;
        __syncthreads();
    }
}

__device__ __forceinline__ void verify_ple_conv(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M,
                                uint32_t cfg, uint32_t wg, uint32_t nwg, uint32_t tid,
                                const uint32_t* __restrict__ status) {
    const auto* norm_all = reinterpret_cast<const float*>(op.ptr0);
    const auto* w = reinterpret_cast<const float*>(op.ptr1);
    auto* hist = reinterpret_cast<float*>(op.ptr2);
    const auto* gated_all = reinterpret_cast<const float*>(op.ptr3);
    auto* hid_all = reinterpret_cast<float*>(op.ptr4);
    auto* snap = (cfg & 0x1cu) ? reinterpret_cast<float*>(meta.snap_va) : nullptr;
    const uint32_t ch = op.rows, K = op.cols, dil = op.aux0 ? op.aux0 : 1u;
    const uint32_t hist_len = (K - 1u) * dil;
    const uint64_t hist_floats = static_cast<uint64_t>(ch) * hist_len;
    const uint32_t tk = (cfg >> 3) & 3u;
    for (uint32_t c = wg * kThreads + tid; c < ch; c += nwg * kThreads) {
        const float* wc = w + static_cast<uint64_t>(c) * K;
        float* hc0 = hist + static_cast<uint64_t>(c) * hist_len;
        for (uint32_t m = 0u; m < M; ++m) {
            float* hc = (cfg & 0x20u) ? (hc0 + static_cast<uint64_t>(status[1u + m] >> 24) * hist_floats) : hc0;
            const uint32_t par = v_tree_parent(tk, m);
            const float* src = (tk != 0u && snap && m > 0u && hist_len > 0u && par != m - 1u)
                                   ? (snap + static_cast<uint64_t>(par) * hist_floats + static_cast<uint64_t>(c) * hist_len)
                                   : hc;
            const float x = norm_all[static_cast<uint64_t>(m) * ch + c];
            float acc = x * wc[K - 1u];
            for (uint32_t k = 0u; k + 1u < K; ++k) acc = fmaf(src[k * dil], wc[k], acc);
            if (hist_len > 0u) {
                for (uint32_t h = 0u; h + 1u < hist_len; ++h) hc[h] = src[h + 1u];
                hc[hist_len - 1u] = x;
            }
            const float silu = acc / (1.0f + __expf(-acc));
            hid_all[static_cast<uint64_t>(m) * ch + c] += gated_all[static_cast<uint64_t>(m) * ch + c] + silu;
            if (snap && (m + 1u) < M && m < (kMaxM - 1u) && hist_len > 0u) {
                float* sn = snap + static_cast<uint64_t>(m) * hist_floats + static_cast<uint64_t>(c) * hist_len;
                for (uint32_t h = 0u; h < hist_len; ++h) sn[h] = hc[h];
            }
        }
    }
}

__device__ void verify_qk_rope(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M, uint32_t pos0,
                               uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* w = reinterpret_cast<const float*>(op.ptr1);
    const auto* inv_freq = reinterpret_cast<const float*>(op.ptr3);
    auto* x_all = reinterpret_cast<float*>(op.ptr0);
    const uint32_t heads = op.rows, hd = op.cols;
    const uint32_t rot_dim = op.ptr4 ? static_cast<uint32_t>(op.ptr4) : hd;
    const uint32_t half = rot_dim >> 1;
    const uint32_t stride = meta.stride_elems ? meta.stride_elems : (heads * hd);
    const bool skip_rms = (op.flags & SkipRms) != 0u;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t tot = M * heads;
    __shared__ float s_qk[1024];  // 4 waves x 256 floats (4 KiB): V1 LDS staging eliminates partial-RoPE global RAW
    float* sb = s_qk + wave * 256u;
    for (uint32_t base = wg * 4u; base < tot; base += nwg * 4u) {
        const uint32_t idx = base + wave;
        const bool active = (idx < tot);
        const uint32_t m = active ? (idx / heads) : 0u;
        const uint32_t h = active ? (idx % heads) : 0u;
        float* v = active ? (x_all + static_cast<uint64_t>(m) * stride + static_cast<uint64_t>(h) * hd) : nullptr;
        if (active && hd <= 256u) {
            float ss = 0.0f;
            for (uint32_t i = lane; i < hd; i += 64u) {
                const float x = v[i];
                sb[i] = x;
                ss = fmaf(x, x, ss);
            }
            if (!skip_rms) {
                const float inv = rsqrtf(wave_sum(ss) / static_cast<float>(hd) + op.eps);
                for (uint32_t i = lane; i < hd; i += 64u) sb[i] = sb[i] * inv * (w ? w[i] : 1.0f);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __syncthreads();
        if (active && hd <= 256u) {
            const float pos = static_cast<float>(pos0 + m);
            for (uint32_t i = lane; i < half; i += 64u) {
                const float ang = pos * inv_freq[i];
                float s, c;
                __sincosf(ang, &s, &c);
                const float a = sb[i], b = sb[i + half];
                v[i] = a * c - b * s;
                v[i + half] = b * c + a * s;
            }
            if (!skip_rms) {
                for (uint32_t i = 2u * half + lane; i < hd; i += 64u) v[i] = sb[i];
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __syncthreads();
    }
}

__device__ void verify_kv_store(const VjVmOpDesc& op, uint32_t M, uint32_t pos0,
                                uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto& kd = *reinterpret_cast<const KvStoreDesc*>(op.ptr0);
    const auto* k_all = reinterpret_cast<const float*>(kd.k);
    const auto* v_all = reinterpret_cast<const float*>(kd.v);
    auto* kc = reinterpret_cast<uint16_t*>(kd.k_cache);
    auto* vc = reinterpret_cast<uint16_t*>(kd.v_cache);
    const auto* pt = reinterpret_cast<const uint32_t*>(kd.page_table);
    const uint32_t width = kd.heads * kd.dim;
    const uint32_t tot = M * width;
    for (uint32_t idx = wg * kThreads + tid; idx < tot; idx += nwg * kThreads) {
        const uint32_t m = idx / width, i = idx % width;
        const uint32_t pos = pos0 + m;
        const uint32_t pg = pt[pos / kd.page_tokens];
        const uint32_t off = pos % kd.page_tokens;
        const uint64_t dst = (static_cast<uint64_t>(pg) * kd.page_tokens + off) * width + i;
        kc[dst] = __half_as_ushort(__float2half_rn(k_all[idx]));
        vc[dst] = __half_as_ushort(__float2half_rn(v_all[idx]));
    }
}

__device__ void verify_flash_gqa(const VjVmOpDesc& op, const VerifyOpMeta& meta, uint32_t M, uint32_t pos0,
                                 uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto& f = *reinterpret_cast<const VjVmFlashDesc*>(op.ptr0);
    const auto* q_all = reinterpret_cast<const float*>(f.q);
    const auto* kc = reinterpret_cast<const uint16_t*>(f.k_cache);
    const auto* vc = reinterpret_cast<const uint16_t*>(f.v_cache);
    auto* out_all = reinterpret_cast<float*>(f.out);
    const auto* pt = reinterpret_cast<const uint32_t*>(f.page_table);
    const uint32_t qh_n = f.q_heads, kvh_n = f.kv_heads, hd = f.head_dim;
    const uint32_t grp = f.gqa_group ? f.gqa_group : (qh_n / kvh_n);
    const uint32_t q_off = f.reserved;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t tot = M * qh_n;
    const uint32_t stride_q = meta.stride_elems ? meta.stride_elems : (qh_n * hd);
    const uint32_t stride_o = qh_n * hd;
    const uint32_t kv_w = kvh_n * hd;
    for (uint32_t idx = wg * 4u + wave; idx < tot; idx += nwg * 4u) {
        const uint32_t m = idx / qh_n, qh = idx % qh_n;
        const uint32_t kvh = (qh + q_off) / grp;
        const uint32_t ctx = pos0 + m + 1u;
        const float* q = q_all + static_cast<uint64_t>(m) * stride_q + static_cast<uint64_t>(qh) * hd;
        float q0 = (lane < hd) ? q[lane] * f.scale : 0.0f;
        float q1 = (lane + 64u < hd) ? q[lane + 64u] * f.scale : 0.0f;
        float q2 = (lane + 128u < hd) ? q[lane + 128u] * f.scale : 0.0f;
        float q3 = (lane + 192u < hd) ? q[lane + 192u] * f.scale : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float mx = -1e30f, l = 0.0f;
        for (uint32_t t = 0u; t < ctx; ++t) {
            const uint32_t pg = pt[t / f.page_tokens], off = t % f.page_tokens;
            const uint64_t base = (static_cast<uint64_t>(pg) * f.page_tokens + off) * kv_w + static_cast<uint64_t>(kvh) * hd;
            float s = 0.0f;
            if (lane < hd) s = fmaf(q0, f16(kc[base + lane]), s);
            if (lane + 64u < hd) s = fmaf(q1, f16(kc[base + lane + 64u]), s);
            if (lane + 128u < hd) s = fmaf(q2, f16(kc[base + lane + 128u]), s);
            if (lane + 192u < hd) s = fmaf(q3, f16(kc[base + lane + 192u]), s);
            s = wave_sum(s);
            const float nmx = fmaxf(mx, s);
            const float a = __expf(mx - nmx), b = __expf(s - nmx);
            l = l * a + b;
            o0 = o0 * a + ((lane < hd) ? b * f16(vc[base + lane]) : 0.0f);
            o1 = o1 * a + ((lane + 64u < hd) ? b * f16(vc[base + lane + 64u]) : 0.0f);
            o2 = o2 * a + ((lane + 128u < hd) ? b * f16(vc[base + lane + 128u]) : 0.0f);
            o3 = o3 * a + ((lane + 192u < hd) ? b * f16(vc[base + lane + 192u]) : 0.0f);
            mx = nmx;
        }
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        float* o = out_all + static_cast<uint64_t>(m) * stride_o + static_cast<uint64_t>(qh) * hd;
        if (lane < hd) o[lane] = o0 * inv_l;
        if (lane + 64u < hd) o[lane + 64u] = o1 * inv_l;
        if (lane + 128u < hd) o[lane + 128u] = o2 * inv_l;
        if (lane + 192u < hd) o[lane + 192u] = o3 * inv_l;
    }
}

__device__ void verify_argmax(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];
    const auto& ad = *reinterpret_cast<const ArgmaxDesc*>(op.ptr0);
    const auto* logits_all = reinterpret_cast<const float*>(ad.logits);
    auto* out_pairs = reinterpret_cast<uint32_t*>(ad.out_next);
    const uint32_t rows = ad.rows, row_off = ad.row_offset;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    for (uint32_t m = wg; m < M; m += nwg) {
        const float* lg = logits_all + static_cast<uint64_t>(m) * rows;
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        for (uint32_t r = tid; r < rows; r += kThreads) {
            const float v = lg[r];
            if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
        }
        #pragma unroll
        for (uint32_t off = 32u; off > 0u; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const uint32_t oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_val[wave] = bv; s_idx[wave] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_val[0];
            uint32_t gi = s_idx[0];
            for (uint32_t w = 1u; w < 4u; ++w)
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
            out_pairs[2u * m] = row_off + gi;
            out_pairs[2u * m + 1u] = __float_as_uint(gv);
        }
        __syncthreads();
    }
}

// FFN ops: RouterTopK, EVICT-deduplicated MoE Q4/Q8 GEMV, ActMulQ8, MoeCombine, ElementF32
__device__ void verify_router_topk(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* lg_all = reinterpret_cast<const float*>(op.ptr0);
    auto* ids_all = reinterpret_cast<uint32_t*>(op.ptr1);
    auto* wt_all = reinterpret_cast<float*>(op.ptr2);
    const auto* bias = reinterpret_cast<const float*>(op.ptr3);
    const uint32_t experts = op.cols, k = op.aux0;
    const bool sig = (op.flags & SigmoidRouter) != 0u;
    const bool norm = (op.flags & RouterNorm) != 0u;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    __shared__ float s_prob[512];
    __shared__ float s_sel[512];
    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];
    for (uint32_t m = wg; m < M; m += nwg) {
        const float* lg = lg_all + static_cast<uint64_t>(m) * experts;
        uint32_t* out_ids = ids_all + static_cast<uint64_t>(m) * k;
        float* out_w = wt_all + static_cast<uint64_t>(m) * k;
        for (uint32_t e = tid; e < experts && e < 512u; e += kThreads) {
            const float z = lg[e];
            if (sig) {
                const float p = 1.0f / (1.0f + __expf(-z));
                s_prob[e] = p;
                s_sel[e] = p + (bias ? bias[e] : 0.0f);
            } else {
                s_prob[e] = z;
                s_sel[e] = z;
            }
        }
        __syncthreads();
        float mx = -INFINITY;
        for (uint32_t j = 0u; j < k; ++j) {
            float bv = -INFINITY;
            uint32_t bi = 0xffffffffu;
            for (uint32_t e = tid; e < experts && e < 512u; e += kThreads) {
                const float v = s_sel[e];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            #pragma unroll
            for (uint32_t off = 32u; off > 0u; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 64);
                const uint32_t oi = __shfl_xor(bi, off, 64);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_val[wave] = bv; s_idx[wave] = bi; }
            __syncthreads();
            if (tid == 0u) {
                float gv = s_val[0];
                uint32_t gi = s_idx[0];
                for (uint32_t w = 1u; w < 4u; ++w)
                    if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
                if (j == 0u) mx = gv;
                out_ids[j] = gi;
                if (gi < 512u) s_sel[gi] = -INFINITY;
            }
            __syncthreads();
        }
        if (tid == 0u) {
            if (sig) {
                float sum = 0.0f;
                for (uint32_t j = 0u; j < k; ++j) { const float p = s_prob[out_ids[j]]; out_w[j] = p; sum += p; }
                if (norm) {
                    const float d = sum < vmm::kRouterNormClamp ? vmm::kRouterNormClamp : sum;
                    for (uint32_t j = 0u; j < k; ++j) out_w[j] /= d;
                }
                if (op.eps != 0.0f && op.eps != 1.0f)
                    for (uint32_t j = 0u; j < k; ++j) out_w[j] *= op.eps;
            } else {
                float denom = 0.0f;
                for (uint32_t j = 0u; j < k; ++j) { const float ev = __expf(s_prob[out_ids[j]] - mx); out_w[j] = ev; denom += ev; }
                for (uint32_t j = 0u; j < k; ++j) out_w[j] /= denom;
            }
        }
        __syncthreads();
    }
}

// EVICT-deduplicated routed MoE Q4Dot8/Q4A8 GEMV across M <= 12 tokens:
// Each unique active expert's weights are streamed in 4-hit chunks across all tokens that selected it.
__device__ void verify_gemv_q4(const VjVmOpDesc& op, uint32_t M, bool act4, uint32_t wg, uint32_t nwg, uint32_t tid,
                               uint32_t* status) {
    const auto* w_base = reinterpret_cast<const uint32_t*>(op.ptr0);
    const auto* wd_base = reinterpret_cast<const uint16_t*>(op.ptr1);
    const auto* x_all = reinterpret_cast<const uint8_t*>(op.ptr2);
    auto* y_all = reinterpret_cast<float*>(op.ptr4);
    const uint32_t rows = op.rows, cols = op.cols;
    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t xd_mul = (act4 && (op.flags & Sub4Activation)) ? 2u : 1u;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if ((op.flags & ExpertIndexed) == 0u) {
        const auto* xd_all = reinterpret_cast<const float*>(op.ptr3);
        const uint64_t xrow_b = static_cast<uint64_t>(nb) * 16u;
        const uint64_t xd_stride = static_cast<uint64_t>(nb) * xd_mul;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
                const uint32_t* wr = w_base + static_cast<uint64_t>(r) * nb * 4u;
                const uint16_t* wdr = wd_base + static_cast<uint64_t>(r) * nb;
                float a = 0.0f;
                for (uint32_t b = sub; b < nb; b += 32u) {
                    const uint4 wv = load_u32x4(wr + b * 4u, true);
                    const uint4 xm = *reinterpret_cast<const uint4*>(x_all + m * xrow_b + b * 16u);
                    int32_t dm = dot8(wv.x, xm.x); dm = dot8(wv.y, xm.y, dm); dm = dot8(wv.z, xm.z, dm); dm = dot8(wv.w, xm.w, dm);
                    a = fmaf(static_cast<float>(dm), f16(wdr[b]) * xd_all[m * xd_stride + b * xd_mul], a);
                }
                a = warp32_sum(a);
                if (sub == 0u) y_all[static_cast<uint64_t>(m) * rows + r] = a;
            }
        }
        return;
    }
    // Routed ExpertIndexed: deduplicate active experts across M * k slots (fail closed if tot_mk > 128 or nu > 128)
    const auto& e = *reinterpret_cast<const VjExpertGemvDesc*>(op.ptr3);
    const auto* ids_all = reinterpret_cast<const uint32_t*>(e.ids);
    const auto* xd_all = reinterpret_cast<const float*>(e.x_scales);
    const uint32_t k = e.k, tot_mk = M * k;
    const bool split_act = (op.flags & ExpertSplitAct) != 0u;
    const uint64_t xrow_b = static_cast<uint64_t>(nb) * 16u;
    const uint64_t xd_stride = static_cast<uint64_t>(nb) * xd_mul;
    const uint64_t w_stride_u32 = e.w_stride / 4u, s_stride_u16 = e.s_stride / 2u;

    constexpr uint32_t kMaxUnique = 128u;
    __shared__ uint32_t s_ueid[kMaxUnique];
    __shared__ uint8_t s_cnt[kMaxUnique];
    __shared__ uint8_t s_mk[kMaxUnique][kMaxM];
    __shared__ uint32_t s_nu;
    __shared__ uint32_t s_ovf;
    if (tid == 0u) {
        uint32_t nu = 0u;
        uint32_t ovf = (tot_mk > 128u) ? 1u : 0u;
        const uint32_t lim = (tot_mk <= 128u) ? tot_mk : 128u;
        for (uint32_t mk = 0u; mk < lim && !ovf; ++mk) {
            const uint32_t eid = ids_all[mk];
            if (eid >= e.experts) continue;
            uint32_t found = nu;
            for (uint32_t u = 0u; u < nu; ++u) {
                if (s_ueid[u] == eid && s_cnt[u] < kMaxM) { found = u; break; }
            }
            if (found == nu) {
                if (nu >= kMaxUnique) { ovf = 1u; break; }
                s_ueid[nu] = eid;
                s_cnt[nu] = 0u;
                ++nu;
            }
            if (s_cnt[found] < kMaxM) {
                s_mk[found][s_cnt[found]++] = static_cast<uint8_t>(mk);
            } else {
                ovf = 1u;
                break;
            }
        }
        s_nu = nu;
        s_ovf = ovf;
        if (ovf && status) atomicOr(status, 4u);
    }
    __syncthreads();
    if (s_ovf) return;
    const uint32_t nu = s_nu;
    const uint32_t row_tiles = (rows + 7u) >> 3;
    const uint32_t total_tiles = nu * row_tiles;
    for (uint32_t tile = wg; tile < total_tiles; tile += nwg) {
        const uint32_t u = tile / row_tiles;
        const uint32_t rt = tile % row_tiles;
        const uint32_t r = rt * 8u + hw;
        if (r >= rows) continue;
        const uint32_t eid = s_ueid[u];
        const uint32_t nc = s_cnt[u];
        const bool stream = (nc == 1u);
        const uint32_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride_u32 + static_cast<uint64_t>(r) * nb * 4u;
        const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;
        for (uint32_t j0 = 0u; j0 < nc; j0 += 4u) {
            const uint32_t bj = (nc - j0 < 4u) ? (nc - j0) : 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint4 wv = load_u32x4(wr + b * 4u, stream);
                const float ws = f16(wdr[b]);
                for (uint32_t dj = 0u; dj < bj; ++dj) {
                    const uint32_t mkj = s_mk[u][j0 + dj];
                    const uint64_t xrj = split_act ? mkj : (mkj / k);
                    const uint4 xj = *reinterpret_cast<const uint4*>(x_all + xrj * xrow_b + b * 16u);
                    int32_t d = dot8(wv.x, xj.x); d = dot8(wv.y, xj.y, d); d = dot8(wv.z, xj.z, d); d = dot8(wv.w, xj.w, d);
                    const float p = static_cast<float>(d) * (ws * xd_all[xrj * xd_stride + b * xd_mul]);
                    if (dj == 0u) a0 += p; else if (dj == 1u) a1 += p; else if (dj == 2u) a2 += p; else a3 += p;
                }
            }
            for (uint32_t dj = 0u; dj < bj; ++dj) {
                float av = (dj == 0u) ? a0 : (dj == 1u) ? a1 : (dj == 2u) ? a2 : a3;
                av = warp32_sum(av);
                if (sub == 0u) y_all[static_cast<uint64_t>(s_mk[u][j0 + dj]) * rows + r] = av;
            }
        }
    }
}

__device__ void verify_gemv_q8_experts(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    if ((op.flags & ExpertIndexed) == 0u) {
        verify_gemv_q8_dense(op, M, wg, nwg, tid);
        return;
    }
    const auto& e = *reinterpret_cast<const VjExpertGemvDesc*>(op.ptr3);
    const auto* w_base = reinterpret_cast<const int8_t*>(op.ptr0);
    const auto* wd_base = reinterpret_cast<const uint16_t*>(op.ptr1);
    const auto* x_all = reinterpret_cast<const int8_t*>(op.ptr2);
    const auto* xd_all = reinterpret_cast<const float*>(e.x_scales);
    const auto* ids_all = reinterpret_cast<const uint32_t*>(e.ids);
    auto* y_all = reinterpret_cast<float*>(op.ptr4);
    const uint32_t rows = op.rows, cols = op.cols, k = e.k, tot_mk = M * k;
    const uint32_t nb = (cols + 31u) >> 5, n16 = cols >> 4;
    const bool split_act = (op.flags & ExpertSplitAct) != 0u;
    const uint64_t w_stride = e.w_stride, s_stride_u16 = e.s_stride / 2u;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t row_tiles = (rows + 7u) >> 3;
    const uint32_t total_tiles = tot_mk * row_tiles;
    for (uint32_t tile = wg; tile < total_tiles; tile += nwg) {
        const uint32_t mk = tile / row_tiles, r = (tile % row_tiles) * 8u + hw;
        if (r >= rows) continue;
        const uint32_t eid = ids_all[mk];
        if (eid >= e.experts) continue;
        const uint64_t xr = split_act ? mk : (mk / k);
        const int8_t* wr = w_base + static_cast<uint64_t>(eid) * w_stride + static_cast<uint64_t>(r) * cols;
        const uint16_t* wdr = wd_base + static_cast<uint64_t>(eid) * s_stride_u16 + static_cast<uint64_t>(r) * nb;
        const int8_t* xm = x_all + xr * cols;
        const float* xdm = xd_all + xr * nb;
        float a = 0.0f;
        for (uint32_t t = sub; t < n16; t += 32u) {
            const uint4 wv = load_u32x4(wr + (t << 4), true);
            const uint4 xv = *reinterpret_cast<const uint4*>(xm + (t << 4));
            const uint32_t b = t >> 1;
            int32_t d = dot4(wv.x, xv.x); d = dot4(wv.y, xv.y, d); d = dot4(wv.z, xv.z, d); d = dot4(wv.w, xv.w, d);
            a = fmaf(static_cast<float>(d), f16(wdr[b]) * xdm[b], a);
        }
        a = warp32_sum(a);
        if (sub == 0u) y_all[static_cast<uint64_t>(mk) * rows + r] = a;
    }
}

__device__ void verify_act_mul_q8(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* gate = reinterpret_cast<const float*>(op.ptr0);
    const auto* up = reinterpret_cast<const float*>(op.ptr1);
    auto* q_all = reinterpret_cast<int8_t*>(op.ptr2);
    auto* sc_all = reinterpret_cast<float*>(op.ptr3);
    const uint32_t rows = op.rows, cols = op.cols, nb = (cols + 31u) >> 5;
    const uint32_t tot_m = M * rows;
    const uint32_t tot_b = tot_m * nb;
    const bool s4 = (op.flags & Sub4Activation) != 0u;
    const bool clamp = (op.flags & SwigluClamp) != 0u;
    const bool geglu = (op.flags & GeGluActivation) != 0u;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    for (uint32_t bi = wg * 8u + hw; bi < tot_b; bi += nwg * 8u) {
        const uint32_t m = bi / nb, blk = bi % nb, c = blk * 32u + sub;
        float v = 0.0f;
        if (c < cols) {
            const uint64_t idx = static_cast<uint64_t>(m) * cols + c;
            float g = gate[idx], u = up[idx];
            if (clamp) { g = fminf(g, op.eps); u = fmaxf(-op.eps, fminf(u, op.eps)); }
            float act;
            if (geglu) {
                const float z = 0.7978845608f * (g + 0.044715f * g * g * g);
                act = g / (1.0f + __expf(-2.0f * z));
            } else {
                act = g / (1.0f + __expf(-g));
            }
            v = act * u;
        }
        int8_t* qr = q_all + static_cast<uint64_t>(m) * (s4 ? nb * 16u : cols);
        float* sr = sc_all + static_cast<uint64_t>(m) * nb * (s4 ? 2u : 1u);
        quant_block(s4, blk, c, cols, v, qr, sr, sub);
    }
}

__device__ void verify_moe_combine(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* x = reinterpret_cast<const float*>(op.ptr0);
    const auto* sh = reinterpret_cast<const float*>(op.ptr1);
    const auto* w = reinterpret_cast<const float*>(op.ptr2);
    auto* y = reinterpret_cast<float*>(op.ptr3);
    const uint32_t k = op.aux0, cols = op.cols, tot = M * cols;
    for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
        const uint32_t m = i / cols, d = i % cols;
        float a = sh ? sh[i] : 0.0f;
        for (uint32_t j = 0u; j < k; ++j)
            a = fmaf(w[static_cast<uint64_t>(m) * k + j], x[(static_cast<uint64_t>(m) * k + j) * cols + d], a);
        y[i] = a;
    }
}

__device__ void verify_element_f32(const VjVmOpDesc& op, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* a = reinterpret_cast<const float*>(op.ptr0);
    const auto* b = reinterpret_cast<const float*>(op.ptr1);
    auto* y = reinterpret_cast<float*>(op.ptr2);
    const uint32_t tot = M * op.rows * op.cols;
    for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
        if (op.opcode == ResidualAddF32) y[i] = a[i] + b[i];
        else { const float g = a[i]; y[i] = (g / (1.0f + __expf(-g))) * b[i]; }
    }
}

}  // namespace

#define VJ_VERIFY_LOOP_BEGIN \
    const uint32_t tid0 = threadIdx.x, wg0 = blockIdx.x, nwg0 = gridDim.x; \
    const uint32_t sense_ov = cfg & 3u; \
    asm volatile("buffer_wbinvl1" ::: "memory"); \
    for (uint32_t pc = 0u; pc < num_ops; ++pc) { \
        const VjVmOpDesc& op = program[pc]; \
        const VerifyOpMeta& mt = meta[pc]; \
        uint32_t tid = tid0, wg = wg0, nwg = nwg0; \
        asm volatile("" : "+v"(tid), "+s"(wg), "+s"(nwg)); \
        if (op.opcode == GridBarrier) { if (barrier_op(op, sense_ov, status)) return; continue; } \
        if (common_verify_op(op, mt, M, wg, nwg, tid, status)) {}

#define VJ_VERIFY_LOOP_END \
        else unknown(status, tid); \
        __syncthreads(); \
        if (op.flags & BarrierAfter) return; \
    }

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_verify_gdn_block(const VjVmOpDesc* __restrict__ program,
                            const VerifyOpMeta* __restrict__ meta,
                            uint32_t num_ops, uint32_t M, uint32_t pos0, uint32_t cfg,
                            uint32_t* __restrict__ status) {
    (void)pos0;
    VJ_VERIFY_LOOP_BEGIN
#if VJ_DENSE_W4
        else if (op.opcode == GemvQ4A8) verify_gemv_q8_dense(op, M, wg, nwg, tid);
#else
        else if (op.opcode == GemvQ8Dp4a) verify_gemv_q8_dense(op, M, wg, nwg, tid);
#endif
        else if (op.opcode == GdnConv) verify_gdn_conv(op, mt, M, cfg, wg, nwg, tid, status);
        else if (op.opcode == GdnDelta) verify_gdn_delta(op, mt, M, cfg, wg, nwg, tid, status);
        else if (op.opcode == GatedNorm) verify_gated_norm(op, mt, M, wg, nwg, tid);
        else if (op.opcode == PleGate) verify_ple_gate(op, M, wg, nwg, tid);
        else if (op.opcode == PleConv) verify_ple_conv(op, mt, M, cfg, wg, nwg, tid, status);
    VJ_VERIFY_LOOP_END
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_verify_attn_block(const VjVmOpDesc* __restrict__ program,
                             const VerifyOpMeta* __restrict__ meta,
                             uint32_t num_ops, uint32_t M, uint32_t pos0, uint32_t cfg,
                             uint32_t* __restrict__ status) {
    VJ_VERIFY_LOOP_BEGIN
        else if (op.opcode == GemvQ8Dp4a) verify_gemv_q8_dense(op, M, wg, nwg, tid);
        else if (op.opcode == GemvF32) verify_gemv_f32(op, M, wg, nwg, tid);
        else if (op.opcode == QkNormRopeKv) verify_qk_rope(op, mt, M, pos0, wg, nwg, tid);
        else if (op.opcode == PagedKvStore) verify_kv_store(op, M, pos0, wg, nwg, tid);
        else if (op.opcode == FlashDecodeGqa) verify_flash_gqa(op, mt, M, pos0, wg, nwg, tid);
        else if (op.opcode == GatedNorm) verify_gated_norm(op, mt, M, wg, nwg, tid);
        else if (op.opcode == ReduceArgmax) verify_argmax(op, M, wg, nwg, tid);
    VJ_VERIFY_LOOP_END
}

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_verify_ffn_block(const VjVmOpDesc* __restrict__ program,
                            const VerifyOpMeta* __restrict__ meta,
                            uint32_t num_ops, uint32_t M, uint32_t pos0, uint32_t cfg,
                            uint32_t* __restrict__ status) {
    (void)pos0;
    VJ_VERIFY_LOOP_BEGIN
        else if (op.opcode == GemvQ4Dot8 || op.opcode == GemvQ4A8) verify_gemv_q4(op, M, op.opcode == GemvQ4Dot8, wg, nwg, tid, status);
        else if (op.opcode == GemvQ8Dp4a) verify_gemv_q8_experts(op, M, wg, nwg, tid);
        else if (op.opcode == GemvF32) verify_gemv_f32(op, M, wg, nwg, tid);
        else if (op.opcode == MoeRouterTopK) verify_router_topk(op, M, wg, nwg, tid);
        else if (op.opcode == ActMulQ8) verify_act_mul_q8(op, M, wg, nwg, tid);
        else if (op.opcode == MoeExpertCombine) verify_moe_combine(op, M, wg, nwg, tid);
        else if (op.opcode == ResidualAddF32 || op.opcode == ActMulF32) verify_element_f32(op, M, wg, nwg, tid);
    VJ_VERIFY_LOOP_END
}
