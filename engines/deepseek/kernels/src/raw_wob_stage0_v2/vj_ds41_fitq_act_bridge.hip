// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// FITQ 1.0 §§5.5, 7: one vector per grid Y. Grid = block = 512 (K=5120)
// or 384 (K=768). Finite inputs with representable FP32 butterflies and step.
// Output = Header followed immediately by K signed bytes. For aligned dot4
// loads, place the header 8 bytes before a 16-byte boundary.
#include <stdint.h>
#include <stddef.h>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define BRIDGE_FN __device__ __forceinline__
#else
#define BRIDGE_FN inline
#endif

namespace fitq_act {
using U = uint32_t;
struct alignas(8) Args {
    uint64_t x, signs_in, out; // null signs = all positive; otherwise K/32 LE words
    U dim, fp16;               // fp16 = 0 for float, 1 for half
};
struct Header {
    float act_scale; // GemvArgs.step (not unit)
    int32_t sum_q;   // GemvArgs.suma, before the weight centre correction
};
static_assert(sizeof(Args) == 32 && offsetof(Args, dim) == 24);
static_assert(sizeof(Header) == 8 && offsetof(Header, sum_q) == 4);

BRIDGE_FN float apply_sign(float x, U bits, U i) {
    return ((bits >> (i & 31)) & 1) ? -x : x;
}
BRIDGE_FN float butterfly(float x, float peer, U high) {
    return peer + (high ? -x : x);
}
BRIDGE_FN void finish(float& lo, float& hi) {
    constexpr float norm = 0.08838834764831844f; // 1/sqrt(128)
    float a = lo, b = hi;
    lo = (a + b) * norm;
    hi = (a - b) * norm;
}
// A representable subnormal step can have an infinite reciprocal. Scale both
// operands by an exact power of two on this uniform cold path, not the header.
BRIDGE_FN float prepare_inv(float step, float* v, U count) {
    if (__builtin_expect(step < 0x1p-126f, 0)) {
        step *= 0x1p64f;
        for (U i = 0; i < count; ++i) v[i] *= 0x1p64f;
    }
    return step > 0.f ? 1.f / step : 0.f;
}
BRIDGE_FN int quant(float x, float inv) {
    return int(__builtin_nearbyintf(__builtin_fminf(127.f, __builtin_fmaxf(-127.f, x * inv))));
}

#ifdef __HIPCC__
template<class T> using Global = T __attribute__((address_space(1)))*;
template<class T> BRIDGE_FN Global<T> ptr(uint64_t a) { return reinterpret_cast<Global<T>>(a); }

// XOR partners preserve Sylvester order. Row rotate by 8 is XOR 8 in a
// 16-lane row. Only the half-wave swap needs a variable-address permute.
template<int M, class T> BRIDGE_FN T peer(T x, U lane) {
    int v = __builtin_bit_cast(int, x);
    if constexpr (M == 1 || M == 2 || M == 8)
        v = __builtin_amdgcn_mov_dpp(v, M == 1 ? 0xb1 : M == 2 ? 0x4e : 0x128, 15, 15, true);
    else if constexpr (M == 7)
        v = __builtin_amdgcn_mov_dpp(v, 0x141, 15, 15, true); // row_half_mirror
    else if constexpr (M < 32)
        v = __builtin_amdgcn_ds_swizzle(v, (M << 10) | 31);
    else
        v = __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, v);
    return __builtin_bit_cast(T, v);
}
template<int M, int N> BRIDGE_FN void stage(float (&v)[N], U lane) {
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] = butterfly(v[i], peer<M>(v[i], lane), lane & M);
}
// Unsigned order agrees with FP32 order on nonnegative finite magnitudes.
// A half-row mirror exchanges the two quads just as well as XOR 4 for
// reduction (not for FWHT) and avoids the DS round trip.
BRIDGE_FN U combine(U a, U b) { return a > b ? a : b; }
BRIDGE_FN int combine(int a, int b) { return a + b; }
template<int M, class T> BRIDGE_FN T reduce(T x, U lane) {
    x = combine(x, peer<M == 4 ? 7 : M>(x, lane));
    if constexpr (M > 1) return reduce<M/2>(x, lane);
    return x;
}

// Branch on dtype once per vector, not between individual VMEM loads.
template<class T, int Waves, int N>
BRIDGE_FN void load(uint64_t x, U base, float (&v)[N]) {
    auto in = ptr<const T>(x);
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] = float(in[base + (i/2) * (128*Waves) + (i%2) * 64]);
}

struct Scratch { U maxima[8]; int sums[8]; };
// Each wave handles one H128 at a time in each register pair. Interleave
// independent pairs across the same stage, retaining all FP32 results until
// every wave sees the vector maximum. No materialized rotation in LDS/VMEM.
// Lds: the vector already sits in this workgroup's LDS (merged raw_wob_mega), same FP32 values as a.x.
template<int Waves, int Blocks, bool FromPair=false, class Local=decltype(nullptr)>
BRIDGE_FN Header bridge(Args a, Scratch& s, float lo=0.f, float hi=0.f, Local local=nullptr, const float* lds=nullptr) {
    const U lane = threadIdx.x & 63;
    const U wave = __builtin_amdgcn_readfirstlane((threadIdx.x >> 6) & 7);
    const U base = wave * 128 + lane;
    constexpr U stride = Waves * 128;
    float v[2 * Blocks];
    if constexpr (FromPair) {
        static_assert(Blocks == 1);
        v[0] = lo; v[1] = hi; // fused GU: two registers, not a global intermediate
    } else if (lds) {
#pragma unroll
        for (int i = 0; i < 2 * Blocks; ++i) v[i] = lds[base + (i/2) * stride + (i%2) * 64];
    } else if (a.fp16) load<_Float16, Waves>(a.x, base, v);
    else load<float, Waves>(a.x, base, v);
    if (a.signs_in) {
        U bits[2 * Blocks];
#pragma unroll
        for (int b = 0; b < Blocks; ++b) {
            U word = (base + b * stride) >> 5;
            bits[2*b]   = ptr<const U>(a.signs_in)[word];
            bits[2*b+1] = ptr<const U>(a.signs_in)[word + 2];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < 2 * Blocks; ++i) v[i] = apply_sign(v[i], bits[i], lane);
    }
    stage<1>(v, lane); stage<2>(v, lane); stage<4>(v, lane);
    stage<8>(v, lane); stage<16>(v, lane); stage<32>(v, lane);
    float peak = 0;
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
        finish(v[2*b], v[2*b+1]);
        peak = __builtin_fmaxf(peak, __builtin_fabsf(v[2*b]));
        peak = __builtin_fmaxf(peak, __builtin_fabsf(v[2*b+1]));
    }
    U wave_peak = reduce<32>(__builtin_bit_cast(U, peak), lane);
    if (!lane) s.maxima[wave] = wave_peak;
    __syncthreads();

    // Replicate the eight-way reduction in every wave to avoid a broadcast
    // barrier. The short shape pads two entries with the identity, not data.
    U slot = lane & 7;
    U m = reduce<4>(slot < Waves ? s.maxima[slot] : 0u, lane);
    float step = __builtin_bit_cast(float, m) / 127.f;
    float inv = prepare_inv(step, v, 2 * Blocks);
    auto q = ptr<int8_t>(a.out + sizeof(Header));
    int sum = 0;
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
        U j = base + b * stride;
        int l = quant(v[2*b], inv), h = quant(v[2*b+1], inv);
        if constexpr (__is_same(Local, decltype(nullptr))) {
            q[j] = int8_t(l); q[j+64] = int8_t(h);
        } else {
            local[j] = int8_t(l); local[j+64] = int8_t(h);
        }
        sum += l + h;
    }
    sum = reduce<32>(sum, lane);
    if (!lane) s.sums[wave] = sum;
    if constexpr (__is_same(Local, decltype(nullptr))) __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if constexpr (!__is_same(Local, decltype(nullptr))) {
        return {step, reduce<4>(slot < Waves ? s.sums[slot] : 0, lane)};
    }
    if (!wave) {
        sum = reduce<4>(slot < Waves ? s.sums[slot] : 0, lane);
        if (!lane) {
            auto hdr = ptr<Header>(a.out);
            hdr->act_scale = step;
            hdr->sum_q = sum;
        }
    }
    return {};
}
#endif
} // namespace fitq_act
#undef BRIDGE_FN

#if defined(__HIPCC__) && !defined(VJ_FITQ_HELPERS_ONLY)
extern "C" __global__ __launch_bounds__(512) void vj_ds41_fitq_act_bridge(fitq_act::Args a) {
    __shared__ fitq_act::Scratch s;
    if (!blockIdx.x && a.dim == 5120 && blockDim.x == 512) {
        a.x += blockIdx.y * 5120u * (a.fp16 ? 2u : 4u);
        a.out += blockIdx.y * 5136u;
        fitq_act::bridge<8, 5>(a, s);
    }
    else if (!blockIdx.x && a.dim == 768 && blockDim.x == 384) {
        // Routed down uses six FP32 vectors, with 8 B pad after each frame.
        a.x += blockIdx.y * 768u * (a.fp16 ? 2u : 4u);
        a.out += blockIdx.y * 784u;
        fitq_act::bridge<6, 1>(a, s);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
