// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/vj_ds41_verify_router_v2.hpp"
#include <math.h>
#include <stddef.h>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define VJ_V2_INLINE __device__ __forceinline__
#define VJ_V2_UNROLL _Pragma("unroll")
#else
#define VJ_V2_INLINE inline
#define VJ_V2_UNROLL
#endif

namespace vjds41routerv2 {
namespace {
struct alignas(16) F4 { float x, y, z, w; };
struct alignas(16) U4 { uint32_t x, y, z, w; };
#if defined(__HIPCC__)
template<class T> using Global = T __attribute__((address_space(1)))*;
#else
template<class T> using Global = T*;
#endif

template<bool Stream, class T>
VJ_V2_INLINE T load(Global<const T> p) {
#if defined(__HIPCC__)
    if constexpr (sizeof(T) == 16) {
        using Vec = uint32_t __attribute__((ext_vector_type(4)));
        const auto v = reinterpret_cast<Global<const Vec>>(p);
        if constexpr (Stream) return __builtin_bit_cast(T, __builtin_nontemporal_load(v));
        else return __builtin_bit_cast(T, *v);
    } else if constexpr (Stream) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
#else
    T v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
#endif
}

VJ_V2_INLINE float as_float(uint32_t bits) {
    float f;
    __builtin_memcpy(&f, &bits, sizeof f);
    return f;
}
VJ_V2_INLINE F4 bf16(uint32_t a, uint32_t b) {
    return {as_float(a << 16), as_float(a & 0xffff0000u), as_float(b << 16), as_float(b & 0xffff0000u)};
}

VJ_V2_INLINE void dot4(F4 w, Global<const F4> x, uint32_t M, float (&acc)[kMaxM]) {
    VJ_V2_UNROLL
    for (uint32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
            // Activations are reused by every expert WG; stream only weights.
            const F4 v = load<false>(x + m * (kDim / 4));
            float s = fmaf(w.x, v.x, acc[m]);
            s = fmaf(w.y, v.y, s);
            s = fmaf(w.z, v.z, s);
            acc[m] = fmaf(w.w, v.w, s);
        }
    }
}

// Keep scalar GEMV's per-token FMA chains unchanged. Each weight group is
// loaded once by its owner thread and used by every token before advancing K.
template<bool Bf16, bool Fast>
VJ_V2_INLINE void accumulate(LogitsArgs a, uint32_t row, uint32_t tid, float (&acc)[kMaxM]) {
    if constexpr (Bf16) {
        const auto w = reinterpret_cast<Global<const U4>>(a.w) + row * (kDim / 8);
        const auto x = reinterpret_cast<Global<const F4>>(a.x);
        for (uint32_t c = tid; c < kDim / 8; c += kWave) {
            const U4 v = load<true>(w + c);
            dot4(bf16(v.x, v.y), x + c * 2u, a.M, acc);
            dot4(bf16(v.z, v.w), x + c * 2u + 1u, a.M, acc);
        }
    } else {
        // FP32 slow mode also vector-loads, but only one lane owns the
        // ascending-column serial FMA chain (Fast=false, tid=0).
        const auto w = reinterpret_cast<Global<const F4>>(a.w) + row * (kDim / 4);
        const auto x = reinterpret_cast<Global<const F4>>(a.x);
        for (uint32_t c = tid; c < kDim / 4; c += Fast ? kF32Threads : 1u)
            dot4(load<true>(w + c), x + c, a.M, acc);
    }
}

VJ_V2_INLINE float fold_waves(float w0, float w1, float w2, float w3) {
    // Match the scalar fast-FP32 GEMV's left-associated wave fold.
    return w0 + w1 + w2 + w3;
}

VJ_V2_INLINE bool valid(LogitsArgs a) {
    return a.M >= kMinM && a.M <= kMaxM && a.w_fmt <= 1u && a.fast <= 1u &&
           a.logits_stride == kLogitsStride && a.x && a.w && a.logits;
}
} // namespace
} // namespace vjds41routerv2

#if defined(__HIPCC__)
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_verify_router_logits_v2(const vjds41routerv2::LogitsArgs a) {
    using namespace vjds41routerv2;
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (row >= kRows || !valid(a)) return;
    auto y = reinterpret_cast<Global<float>>(a.logits) + row;
    float acc[kMaxM]{};
    if (a.w_fmt == 1u) {
        accumulate<true, false>(a, row, tid, acc);
    } else if (a.fast) {
        accumulate<false, true>(a, row, tid, acc);
    } else {
        if (tid != 0u) return;
        accumulate<false, false>(a, row, 0u, acc);
        VJ_V2_UNROLL
        for (uint32_t m = 0; m < kMaxM; ++m)
            if (m < a.M) __builtin_nontemporal_store(acc[m], y + m * kLogitsStride);
        return;
    }

    const uint32_t lane = tid & (kWave - 1), wave = tid / kWave;
    __shared__ float partial[kMaxM][kF32Threads / kWave];
    VJ_V2_UNROLL
    for (uint32_t m = 0; m < kMaxM; ++m) {
        if (m < a.M) {
            float v = acc[m];
            VJ_V2_UNROLL
            for (uint32_t mask = 32; mask; mask >>= 1) v += __shfl_xor(v, mask, kWave);
            if (lane == 0) {
                if (a.w_fmt == 1u) __builtin_nontemporal_store(v, y + m * kLogitsStride);
                else partial[m][wave] = v;
            }
        }
    }
    if (a.w_fmt == 1u) return;
    __syncthreads();
    if (tid == 0) {
        VJ_V2_UNROLL
        for (uint32_t m = 0; m < kMaxM; ++m) {
            if (m < a.M) {
                const float* p = partial[m];
                __builtin_nontemporal_store(fold_waves(p[0], p[1], p[2], p[3]), y + m * kLogitsStride);
            }
        }
    }
}
#else
// Same K loop and per-lane arithmetic as the kernel, with a CPU Wave64 tree.
static inline bool vj_ds41_verify_router_logits_v2_cpu_run(vjds41routerv2::LogitsArgs a) {
    using namespace vjds41routerv2;
    if (!valid(a)) return false;
    auto* out = reinterpret_cast<float*>(a.logits);
    for (uint32_t r = 0; r < kRows; ++r) {
        float lanes[kF32Threads][kMaxM]{};
        const uint32_t n = a.w_fmt == 1u ? kWave : a.fast ? kF32Threads : 1;
        for (uint32_t t = 0; t < n; ++t) {
            if (a.w_fmt == 1u) accumulate<true, false>(a, r, t, lanes[t]);
            else if (a.fast) accumulate<false, true>(a, r, t, lanes[t]);
            else accumulate<false, false>(a, r, t, lanes[t]);
        }
        for (uint32_t m = 0; m < a.M; ++m) {
            for (uint32_t wave = 0; wave < n; wave += kWave)
                for (uint32_t mask = n > 1 ? 32u : 0u; mask; mask >>= 1)
                    for (uint32_t lane = 0; lane < mask; ++lane)
                        lanes[wave + lane][m] += lanes[wave + lane + mask][m];
            const float v = n == kF32Threads ? fold_waves(lanes[0][m], lanes[64][m], lanes[128][m], lanes[192][m]) : lanes[0][m];
            out[m * kLogitsStride + r] = v;
        }
    }
    return true;
}
#endif
#undef VJ_V2_UNROLL
#undef VJ_V2_INLINE
