// SPDX-License-Identifier: AGPL-3.0-only
// DS41 Fast Router FFN norm + logits (VJ_DS41_ROUTER_GEMV=1, gfx906).
//
// One launch per k7 FFN layer replaces the bytecode
//   RmsF32(fc, ffn_norm.weight, eps=1e-20) -> fr[dim]
//   GemvF32(fr, ffn_gate_inp.weight [n_experts, dim]) -> lg[n_experts]
// pair.  Each workgroup computes the FP32 RMS normalised activation into LDS
// once (workgroup 0 also writes fr for k7_quant), then splits its assigned
// output row across all 256 threads (64-lane wave reduction, four waves summed
// in shared memory).  Activation and weight streams use coalesced 128-bit loads
// (bf16: 8 weights per load, fp32: 4 weights per load; 5 x float4 activation groups).
// The router weight is either the lossless BF16 image (WeightRec::bf16_exact, the
// DS41 pack's normal form) or its FP32 image.
//
// ISA contract: <= 40 VGPR, 0 B private scratch, < 24576 B .text, no
// MUBUF->LDS dword loads, no raw inline asm buffer_load or manual vmcnt(>0).
#ifndef VJ_DS41_ROUTER_GEMV_HIP
#define VJ_DS41_ROUTER_GEMV_HIP

#include <stddef.h>
#include <stdint.h>
#include <math.h>

#include "ops/kernels/vj_ds41_spec_abi.hpp"
#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define VJ_RG_HD __host__ __device__ __forceinline__
#define VJ_RG_DEV __device__ __forceinline__
#else
#define VJ_RG_HD inline
#endif
#if defined(VJ_DS41_VERIFY_BATCH_LOGITS)
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#endif

namespace vegajet {
namespace ds41rg {

// Shared host/device scalar arithmetic (the device kernel and the CPU parity test call these).
VJ_RG_HD float rg_bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

VJ_RG_HD float rg_rms_inv(float sumsq, uint32_t dim, float eps) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(sumsq / static_cast<float>(dim) + eps);
#else
    return 1.0f / sqrtf(sumsq / static_cast<float>(dim) + eps);
#endif
}

VJ_RG_HD float rg_norm_elem(float x, float inv, float gamma) {
    return (x * inv) * gamma;
}

VJ_RG_HD float rg_dot_fma(float w, float x, float acc) {
    return fmaf(w, x, acc);
}

}  // namespace ds41rg
}  // namespace vegajet

#if defined(__HIP__) || defined(__HIPCC__)

namespace vegajet {
namespace ds41rg {
namespace dev {

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

using U4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kThreads = 256u;
// dim <= 5120 and dim % 32 == 0 -> at most ceil(5120 / (256 * 4)) = 5 vector groups per thread.
constexpr uint32_t kMaxGroups = 5u;

VJ_RG_DEV void mark_status(uint64_t status_va) {
    if (status_va) atomicOr(reinterpret_cast<GPtr<uint32_t>>(status_va), 1u);
}

VJ_RG_DEV float wave_sum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

VJ_RG_DEV float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
VJ_RG_DEV float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

VJ_RG_DEV float4 ld_f4_nt(const GPtr<const float> p, uint32_t group) {
    const U4 w = __builtin_nontemporal_load(reinterpret_cast<GPtr<const U4>>(p) + group);
    return __builtin_bit_cast(float4, w);
}

VJ_RG_DEV void st_f4_nt(GPtr<float> p, uint32_t group, float4 v) {
    const U4 w = __builtin_bit_cast(U4, v);
    __builtin_nontemporal_store(w, reinterpret_cast<GPtr<U4>>(p) + group);
}

constexpr uint32_t kMaxGroupsBf16 = 3u;  // ceil(5120 / (256 * 8)): 8 bf16 per 128-bit load

template <bool kBf16>
VJ_RG_DEV void dot_rows(const uint64_t w_va, const float4* s_fr4, float* s_red, float* lg,
                        uint32_t dim, uint32_t rows, uint32_t wg, uint32_t nwg,
                        uint32_t tid, uint32_t lane, uint32_t wave) {
    const GPtr<const U4> wp128 = reinterpret_cast<GPtr<const U4>>(w_va);
    for (uint32_t r = wg; r < rows; r += nwg) {
        float acc = 0.0f;
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(dim);
        if constexpr (kBf16) {
            const uint32_t groups8 = dim >> 3;
            const size_t row_grp = row_off >> 3;
            #pragma unroll
            for (uint32_t p = 0; p < kMaxGroupsBf16; ++p) {
                const uint32_t g = tid + p * kThreads;
                if (g < groups8) {
                    const U4 wv = __builtin_nontemporal_load(wp128 + row_grp + g);
                    const float4 f0 = s_fr4[g * 2u + 0u];
                    const float4 f1 = s_fr4[g * 2u + 1u];
                    acc = rg_dot_fma(bf16_lo(wv.x), f0.x, acc);
                    acc = rg_dot_fma(bf16_hi(wv.x), f0.y, acc);
                    acc = rg_dot_fma(bf16_lo(wv.y), f0.z, acc);
                    acc = rg_dot_fma(bf16_hi(wv.y), f0.w, acc);
                    acc = rg_dot_fma(bf16_lo(wv.z), f1.x, acc);
                    acc = rg_dot_fma(bf16_hi(wv.z), f1.y, acc);
                    acc = rg_dot_fma(bf16_lo(wv.w), f1.z, acc);
                    acc = rg_dot_fma(bf16_hi(wv.w), f1.w, acc);
                }
            }
        } else {
            const uint32_t groups4 = dim >> 2;
            const size_t row_grp = row_off >> 2;
            #pragma unroll
            for (uint32_t p = 0; p < kMaxGroups; ++p) {
                const uint32_t g = tid + p * kThreads;
                if (g < groups4) {
                    const U4 wv = __builtin_nontemporal_load(wp128 + row_grp + g);
                    const float4 w4 = __builtin_bit_cast(float4, wv);
                    const float4 f = s_fr4[g];
                    acc = rg_dot_fma(w4.x, f.x, acc);
                    acc = rg_dot_fma(w4.y, f.y, acc);
                    acc = rg_dot_fma(w4.z, f.z, acc);
                    acc = rg_dot_fma(w4.w, f.w, acc);
                }
            }
        }
        acc = wave_sum64(acc);
        if (lane == 0u) s_red[wave] = acc;
        __syncthreads();
        if (tid == 0u) lg[r] = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        if (r + nwg < rows) __syncthreads();
    }
}

VJ_RG_DEV void body(const vjds41spec::RouterGemvArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t nwg = gridDim.x;
    const uint32_t dim = a.dim;
    if (dim == 0u || dim > 5120u || (dim & 31u) != 0u || a.rows == 0u || a.rows > 1024u || a.w_fmt > 1u ||
        a.x == 0ull || a.gamma == 0ull || a.w == 0ull || a.fr == 0ull || a.lg == 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    if (wg >= a.rows) return;

    __shared__ float4 s_fr4[1280];  // 5120 fp32; kMaxGroups * 256 groups cover dim <= 5120
    __shared__ float s_red[4];

    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t groups = dim >> 2;
    const GPtr<const float> x = reinterpret_cast<GPtr<const float>>(a.x);
    const GPtr<const float> gamma = reinterpret_cast<GPtr<const float>>(a.gamma);
    GPtr<float> fr_out = reinterpret_cast<GPtr<float>>(a.fr);
    GPtr<float> lg = reinterpret_cast<GPtr<float>>(a.lg);

    // Phase 1: vectorised coalesced 128-bit loads -> RMS reduction -> normalise + gamma -> LDS.
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t p = 0; p < kMaxGroups; ++p) {
        const uint32_t g = tid + p * kThreads;
        if (g < groups) {
            const float4 xv = ld_f4_nt(x, g);
            ss = rg_dot_fma(xv.x, xv.x, ss);
            ss = rg_dot_fma(xv.y, xv.y, ss);
            ss = rg_dot_fma(xv.z, xv.z, ss);
            ss = rg_dot_fma(xv.w, xv.w, ss);
        }
    }
    ss = wave_sum64(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    const float total = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float inv = rg_rms_inv(total, dim, 1e-20f);
    #pragma unroll
    for (uint32_t p = 0; p < kMaxGroups; ++p) {
        const uint32_t g = tid + p * kThreads;
        if (g < groups) {
            const float4 xv = ld_f4_nt(x, g);
            const float4 gv = ld_f4_nt(gamma, g);
            const float4 nv = make_float4(
                rg_norm_elem(xv.x, inv, gv.x),
                rg_norm_elem(xv.y, inv, gv.y),
                rg_norm_elem(xv.z, inv, gv.z),
                rg_norm_elem(xv.w, inv, gv.w));
            s_fr4[g] = nv;
            if (wg == 0u) st_f4_nt(fr_out, g, nv);
        }
    }
    __syncthreads();

    // Phase 2: one output row per workgroup, coalesced 4-column groups; loop for rows > gridDim.x.
    if (a.w_fmt == 1u) dot_rows<true>(a.w, s_fr4, s_red, lg, dim, a.rows, wg, nwg, tid, lane, wave);
    else dot_rows<false>(a.w, s_fr4, s_red, lg, dim, a.rows, wg, nwg, tid, lane, wave);
}

// One Wave64 per row, retaining the original lane-local FMA and XOR orders.
VJ_RG_DEV float router_bf16_row(GPtr<const U4> row, GPtr<const float> x, uint32_t n8, uint32_t lane) {
    float acc = 0.0f;
    for (uint32_t c = lane; c < n8; c += 64u) {
        const U4 wv = __builtin_nontemporal_load(row + c);
        const float4 x0 = ld_f4_nt(x, c * 2u);
        const float4 x1 = ld_f4_nt(x, c * 2u + 1u);
        acc = rg_dot_fma(bf16_lo(wv.x), x0.x, acc);
        acc = rg_dot_fma(bf16_hi(wv.x), x0.y, acc);
        acc = rg_dot_fma(bf16_lo(wv.y), x0.z, acc);
        acc = rg_dot_fma(bf16_hi(wv.y), x0.w, acc);
        acc = rg_dot_fma(bf16_lo(wv.z), x1.x, acc);
        acc = rg_dot_fma(bf16_hi(wv.z), x1.y, acc);
        acc = rg_dot_fma(bf16_lo(wv.w), x1.z, acc);
        acc = rg_dot_fma(bf16_hi(wv.w), x1.w, acc);
    }
    return wave_sum64(acc);
}

// Raw router logits from an already-normalised fp32 activation (VJ_DS41_ZERO_VM_BLOCKS=1). Replaces the
// bytecode GemvF32 left in vj_vm_ffn_block after the fused mHC pre/boundary launch already produced fr.
// Exact VM arithmetic: bf16_exact uses gemv_bf16's 8-column 128-bit lane order + 64-lane wave_sum; fp32 uses
// gemv_f32's fast float4/float2 orders when flags bit0 is set, otherwise the serial per-row FMA chain.
VJ_RG_DEV void router_logits_body(const vjds41spec::RouterLogitsArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t nwg = gridDim.x;
    const uint32_t dim = a.dim;
    if (dim == 0u || dim > 5120u || (dim & 31u) != 0u || a.rows == 0u || a.rows > 1024u || a.w_fmt > 1u ||
        a.x == 0ull || a.w == 0ull || a.y == 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const GPtr<const float> x = reinterpret_cast<GPtr<const float>>(a.x);
    GPtr<float> y = reinterpret_cast<GPtr<float>>(a.y);

    if (a.w_fmt == 1u) {  // lossless BF16 image: exact gemv_bf16 order
        if ((dim & 7u) != 0u) { if (tid == 0u) mark_status(a.status); return; }
        const GPtr<const U4> wp128 = reinterpret_cast<GPtr<const U4>>(a.w);
        const uint32_t n8 = dim >> 3;
        for (uint32_t r = wg * 4u + wave; r < a.rows; r += nwg * 4u) {
            const auto row = wp128 + static_cast<size_t>(r) * n8;
            const float acc = router_bf16_row(row, x, n8, lane);
            if (lane == 0u) y[r] = acc;
        }
        return;
    }

    const GPtr<const float> w = reinterpret_cast<GPtr<const float>>(a.w);
    if ((a.flags & 1u) && (dim & 3u) == 0u) {  // exact gemv_f32 fast=true order
        const uint32_t n4 = dim >> 2;
        if (a.rows <= nwg * 2u && dim >= 256u) {
            __shared__ float sp[4];
            const GPtr<const U4> wp4 = reinterpret_cast<GPtr<const U4>>(a.w);
            const GPtr<const U4> xp4 = reinterpret_cast<GPtr<const U4>>(a.x);
            for (uint32_t r = wg; r < a.rows; r += nwg) {
                const GPtr<const U4> wr4 = wp4 + static_cast<size_t>(r) * static_cast<size_t>(n4);
                float acc = 0.0f;
                for (uint32_t c = tid; c < n4; c += kThreads) {
                    const U4 wv = __builtin_nontemporal_load(wr4 + c);
                    const U4 xv = __builtin_nontemporal_load(xp4 + c);
                    const float4 w4 = __builtin_bit_cast(float4, wv);
                    const float4 x4 = __builtin_bit_cast(float4, xv);
                    acc = rg_dot_fma(w4.x, x4.x, acc);
                    acc = rg_dot_fma(w4.y, x4.y, acc);
                    acc = rg_dot_fma(w4.z, x4.z, acc);
                    acc = rg_dot_fma(w4.w, x4.w, acc);
                }
                acc = wave_sum64(acc);
                if (lane == 0u) sp[wave] = acc;
                __syncthreads();
                if (tid == 0u) y[r] = (sp[0] + sp[1] + sp[2] + sp[3]);
                __syncthreads();
            }
            return;
        }
        const uint32_t n2 = dim >> 1;
        const GPtr<const float2> wp2 = reinterpret_cast<GPtr<const float2>>(a.w);
        const GPtr<const float2> xp2 = reinterpret_cast<GPtr<const float2>>(a.x);
        for (uint32_t r = wg * 4u + wave; r < a.rows; r += nwg * 4u) {
            const GPtr<const float2> wr2 = wp2 + static_cast<size_t>(r) * static_cast<size_t>(n2);
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t c = lane; c < n2; c += 64u) {
                const float2 wv = wr2[c];
                const float2 xv = xp2[c];
                acc = rg_dot_fma(wv.x, xv.x, acc);
                acc = rg_dot_fma(wv.y, xv.y, acc);
            }
            acc = wave_sum64(acc);
            if (lane == 0u) y[r] = acc;
        }
        return;
    }

    // VM gemv_f32 fast=false: serial per-row FMA chain in ascending column order.
    if (tid < 8u) {
        for (uint32_t r = wg * 8u + tid; r < a.rows; r += nwg * 8u) {
            const GPtr<const float> wr = w + static_cast<size_t>(r) * static_cast<size_t>(dim);
            float sum = 0.0f;
            #pragma unroll 1
            for (uint32_t c = 0u; c < dim; ++c) sum = rg_dot_fma(wr[c], x[c], sum);
            y[r] = sum;
        }
    }
}

}  // namespace dev
}  // namespace ds41rg
}  // namespace vegajet

#if defined(VJ_DS41_VERIFY_BATCH_LOGITS)
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_verify_router_logits(const vjds41batch::RouterLogitsMArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= a.M || a.logits_stride < a.logits.rows) return;
    vegajet::ds41rg::dev::router_logits_body(vjds41batch::logits_row(a, m));
}
#elif !defined(VJ_DS41_ROUTER_LOGITS_DEVICE_ONLY)
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_router_logits(const vjds41spec::RouterLogitsArgs a) {
    vegajet::ds41rg::dev::router_logits_body(a);
}

extern "C" __global__ __launch_bounds__(256, 3)
void vj_ds41_router_gemv(const vjds41spec::RouterGemvArgs a) {
    vegajet::ds41rg::dev::body(a);
}
#endif

#undef VJ_RG_HD
#undef VJ_RG_DEV
#else  // host / CPU parity replay of vj_ds41_router_logits (identical loop and reduction order)
extern "C" int vj_ds41_router_logits_cpu_run(const vjds41spec::RouterLogitsArgs& a, uint32_t nwg, float* y_out) {
    const uint32_t dim = a.dim, rows = a.rows;
    if (dim == 0u || dim > 5120u || (dim & 31u) != 0u || rows == 0u || rows > 1024u || a.w_fmt > 1u ||
        a.x == 0ull || a.w == 0ull || a.y == 0ull || !y_out || nwg == 0u)
        return 0;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const float* y = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.y));
    (void)y;
    auto wave_sum64 = [](float v, float* lanes) {
        for (uint32_t mask = 32u; mask != 0u; mask >>= 1u) {
            float tmp[64];
            for (uint32_t i = 0u; i < 64u; ++i) tmp[i] = lanes[i] + lanes[i ^ mask];
            for (uint32_t i = 0u; i < 64u; ++i) lanes[i] = tmp[i];
        }
        (void)v;
        return lanes[0];
    };
    if (a.w_fmt == 1u) {
        if ((dim & 7u) != 0u) return 0;
        const uint16_t* w = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(a.w));
        const uint32_t n8 = dim >> 3;
        for (uint32_t r = 0u; r < rows; ++r) {
            float lanes[64] = {};
            const size_t base = static_cast<size_t>(r) * dim;
            for (uint32_t l = 0u; l < 64u; ++l) {
                float acc = 0.0f;
                for (uint32_t c = l; c < n8; c += 64u) {
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint32_t idx = c * 8u + k;
                        const uint32_t bits = static_cast<uint32_t>(w[base + idx]) << 16;
                        float wv;
                        __builtin_memcpy(&wv, &bits, 4);
                        acc = fmaf(wv, x[idx], acc);
                    }
                }
                lanes[l] = acc;
            }
            y_out[r] = wave_sum64(0.0f, lanes);
        }
        return 1;
    }
    const float* w = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.w));
    if ((a.flags & 1u) && (dim & 3u) == 0u) {
        const uint32_t n4 = dim >> 2;
        if (rows <= nwg * 2u && dim >= 256u) {
            for (uint32_t r = 0u; r < rows; ++r) {
                float tvals[256] = {};
                const float* wr = w + static_cast<size_t>(r) * dim;
                for (uint32_t t = 0u; t < 256u; ++t) {
                    float acc = 0.0f;
                    for (uint32_t c = t; c < n4; c += 256u) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t idx = c * 4u + k;
                            acc = fmaf(wr[idx], x[idx], acc);
                        }
                    }
                    tvals[t] = acc;
                }
                float sp[4];
                for (uint32_t wv = 0u; wv < 4u; ++wv) {
                    float lanes[64];
                    for (uint32_t l = 0u; l < 64u; ++l) lanes[l] = tvals[wv * 64u + l];
                    sp[wv] = wave_sum64(0.0f, lanes);
                }
                y_out[r] = (sp[0] + sp[1] + sp[2] + sp[3]);
            }
            return 1;
        }
        const uint32_t n2 = dim >> 1;
        for (uint32_t r = 0u; r < rows; ++r) {
            float lanes[64] = {};
            const float* wr = w + static_cast<size_t>(r) * dim;
            for (uint32_t l = 0u; l < 64u; ++l) {
                float acc = 0.0f;
                for (uint32_t c = l; c < n2; c += 64u) {
                    acc = fmaf(wr[c * 2u], x[c * 2u], acc);
                    acc = fmaf(wr[c * 2u + 1u], x[c * 2u + 1u], acc);
                }
                lanes[l] = acc;
            }
            y_out[r] = wave_sum64(0.0f, lanes);
        }
        return 1;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* wr = w + static_cast<size_t>(r) * dim;
        float sum = 0.0f;
        for (uint32_t c = 0u; c < dim; ++c) sum = fmaf(wr[c], x[c], sum);
        y_out[r] = sum;
    }
    return 1;
}
#endif  // __HIP__ || __HIPCC__

#endif  // VJ_DS41_ROUTER_GEMV_HIP
