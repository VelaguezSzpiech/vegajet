// SPDX-License-Identifier: AGPL-3.0-only
// DSpark Ultra V3 (opt-in VJ_DS41_DSPARK_ULTRA_V3=1).
// Adds vectorised/M-token f32 router prep, register-accumulator 6-wave MoE
// batches, fused attention rope tails, q_b + KV store, ob+HC-post
// and the single-launch Markov step. All numeric trees match ULTRA_V2.
#ifndef VJ_CPU_EMU
#define VJ_MLA_PART 7
#include "vj_mla_olora_sliding_delta.hip"
#else
#define VJ_DS41_HEAD_CPU_EMU
#define VJ_DS41_CSA_CPU_EMU
#endif
#define VJ_DS41_HEAD_NO_KERNEL
#include "vj_ds41_head.hip"
#include "vj_ds41_rope_ring_device.hpp"
#include "vj_dspark_straight_math.hpp"
#include "vj_dspark_ultra_v2.hpp"
#include "vj_dspark_ultra_v3.hpp"

namespace vjdsparkv3 {
using namespace vjdelta;
using namespace vjds41head;
using namespace vjdsparkstraight;

#ifdef VJ_CPU_EMU
template<class T> using G = T*;
inline int dot8(unsigned w, unsigned x, int d) {
    for (unsigned j = 0; j < 32; j += 4)
        d += (int(((w >> j) & 15) ^ 8) - 8) * (int(((x >> j) & 15) ^ 8) - 8);
    return d;
}
inline float half(uint16_t h) { return w4_f16_to_f32(h); }
#define V3_DEV inline
#define V3_ENTRY extern "C" __global__
#define V3_ENTRY5 extern "C" __global__
#define V3_ENTRY4 extern "C" __global__
#define V3_ENTRY8 extern "C" __global__
#define V3_ENTRY7 extern "C" __global__
#else
template<class T> using G = T __attribute__((address_space(1)))*;
#define V3_DEV __device__ __forceinline__
V3_DEV int dot8(unsigned w, unsigned x, int d) { return __builtin_amdgcn_sdot8(w, x, d, false); }
V3_DEV float half(uint16_t h) { return __half2float(__ushort_as_half(h)); }
#ifdef VJ_DSPARK_V4_HELPERS
#define V3_ENTRY static V3_DEV
#define V3_ENTRY5 static V3_DEV
#define V3_ENTRY4 static V3_DEV
#define V3_ENTRY8 static V3_DEV
#define V3_ENTRY7 static V3_DEV
#else
#define V3_ENTRY extern "C" __global__ __launch_bounds__(256, 6)
#define V3_ENTRY5 extern "C" __global__ __launch_bounds__(256, 5)
#define V3_ENTRY4 extern "C" __global__ __launch_bounds__(256, 4)
#define V3_ENTRY8 extern "C" __global__ __launch_bounds__(256, 8)
#define V3_ENTRY7 extern "C" __global__ __launch_bounds__(256, 7)
#endif
#endif
template<class T> V3_DEV G<T> at(uint64_t a) { return reinterpret_cast<G<T>>(a); }
#ifdef VJ_CPU_EMU
struct U3 { unsigned a, b, c; unsigned operator[](int i) const { return i == 0 ? a : i == 1 ? b : c; } };
struct U4 { unsigned x, y, z, w; unsigned operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; } };
struct F2H { float x, y; float operator[](int i) const { return i == 0 ? x : y; } };
struct F4H { float x, y, z, w; float operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; } };
struct MetaV3 { float scale; int sum; };
V3_DEV unsigned v3_atomic_add(unsigned* p, unsigned v) { return __sync_fetch_and_add(p, v); }
V3_DEV void v3_reset(unsigned* p) { __atomic_store_n(p, 0u, __ATOMIC_RELAXED); }
V3_DEV float v3_exp(float x) { return expf(x); }
V3_DEV int v3_rn(float x) { return static_cast<int>(nearbyintf(x)); }
V3_DEV void v3_shfl_xor_u(unsigned& x, int m) {
    float f = as_f32(x);
    x = as_u32(__shfl_xor(f, m, 64));
}
#else
using U3 = uint32_t __attribute__((ext_vector_type(3)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
struct F2H { float x, y; };
struct F4H { float x, y, z, w; };
struct MetaV3 { float scale; int sum; };
V3_DEV unsigned v3_atomic_add(unsigned* p, unsigned v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
V3_DEV void v3_reset(unsigned* p) { __hip_atomic_store(p, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
V3_DEV float v3_exp(float x) { return __expf(x); }
V3_DEV int v3_rn(float x) { return __float2int_rn(x); }
V3_DEV void v3_shfl_xor_u(unsigned& x, int m) {
    x = __shfl_xor(x, m, 64);
}
#endif
V3_DEV U3 raw_b96(uint64_t va, unsigned off) {
#ifdef VJ_CPU_EMU
    U3 r{}; const auto p = reinterpret_cast<const unsigned char*>(va) + off;
    __builtin_memcpy(&r, p, 12); return r;
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_bit_cast(U3, __builtin_amdgcn_raw_buffer_load_b96(src, off, 0u, 3u));
#endif
}
V3_DEV U4 raw_b128(uint64_t va, unsigned off) {
#ifdef VJ_CPU_EMU
    U4 r{}; const auto p = reinterpret_cast<const unsigned char*>(va) + off;
    __builtin_memcpy(&r, p, 16); return r;
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_bit_cast(U4, __builtin_amdgcn_raw_buffer_load_b128(src, off, 0u, 0u));
#endif
}
V3_DEV uint64_t raw_b64(uint64_t va, unsigned off) {
#ifdef VJ_CPU_EMU
    uint64_t r{};
    __builtin_memcpy(&r, reinterpret_cast<const unsigned char*>(va) + off, 8);
    return r;
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_bit_cast(uint64_t, __builtin_amdgcn_raw_buffer_load_b64(src, off, 0u, 0u));
#endif
}
V3_DEV MetaV3 meta_at_v3(uint64_t va, unsigned i) {
#ifdef VJ_CPU_EMU
    MetaV3 m{};
    __builtin_memcpy(&m, reinterpret_cast<const unsigned char*>(va) + 8ull * i, 8);
    return m;
#else
    return __builtin_bit_cast(MetaV3, raw_b64(va, 8 * i));
#endif
}
V3_DEV U4 nt_load_u4(uint64_t va, unsigned i) {
#ifdef VJ_CPU_EMU
    return at<const U4>(va)[i];
#else
    return __builtin_nontemporal_load(at<const U4>(va) + i);
#endif
}
template<bool Sub4, bool RmsQ8 = false>
V3_DEV void quant_v3(float v, uint32_t b, uint32_t lane, uint64_t q, uint64_t scales) {
    float mx = fabsf(v);
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 8, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
    constexpr float R = Sub4 ? 7.f : 127.f;
    const float inv = mx > 0.f ? R / mx : 0.f;
    const float sc = Sub4 || RmsQ8 ? mx * (1.f / R) : mx / R;
    const float a = Sub4 || RmsQ8 || isfinite(inv) ? v * inv : (v / mx) * R;
    const int cr = v3_rn(a);
    const int lo = Sub4 ? -8 : -127;
    const int hi = int(R);
    const int c = cr < lo ? lo : (cr > hi ? hi : cr);
    if constexpr (Sub4) {
        const uint32_t odd = as_u32(__shfl_xor(as_f32(float(uint32_t(c) & 15u)), 1, 32));
        float total = float(c);
        total += __shfl_xor(total, 16, 32); total += __shfl_xor(total, 8, 32);
        total += __shfl_xor(total, 4, 32); total += __shfl_xor(total, 2, 32);
        total += __shfl_xor(total, 1, 32);
        if (!(lane & 1u)) at<uint8_t>(q)[16u * b + lane / 2] = (uint32_t(c) & 15u) | (odd << 4);
        if (!lane) { at<float>(scales)[2u*b] = sc; at<float>(scales)[2u*b+1] = sc * total; }
    } else {
        at<int8_t>(q)[32u * b + lane] = static_cast<int8_t>(c);
        if (!lane) at<float>(scales)[b] = sc;
    }
}
struct DraftBatchV3 {
    uint64_t table;
    unsigned n, pad;
    template <class T> V3_DEV T get(unsigned q) const {
        T a;
#ifdef VJ_CPU_EMU
        __builtin_memcpy(&a, reinterpret_cast<const T*>(table) + q, sizeof(T));
#else
        __builtin_memcpy(&a, reinterpret_cast<const T __attribute__((address_space(4)))*>(table) + q, sizeof(T));
#endif
        return a;
    }
};
static_assert(sizeof(DraftBatchV3) == 16, "DraftBatchV3");
V3_DEV int dot8x4_v3(U4 w, U4 x) {
    return dot8(w[3], x[3], dot8(w[2], x[2], dot8(w[1], x[1], dot8(w[0], x[0], 0))));
}

// 32-bit raw buffer load helper (same descriptor construction as raw_b64/b128).
V3_DEV uint32_t raw_b32(uint64_t va, unsigned off) {
#ifdef VJ_CPU_EMU
    uint32_t r{};
    __builtin_memcpy(&r, reinterpret_cast<const unsigned char*>(va) + off, 4);
    return r;
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_raw_buffer_load_b32(src, off, 0u, 0u));
#endif
}
// A4 block scale word: MetaV3 is {float scale; int sum;} per block, and the W4A4
// tile / Q3 down paths only consume the first float at byte offset 8*i.
V3_DEV float scale_at_v3(uint64_t va, unsigned i) {
#ifdef VJ_CPU_EMU
    float r{};
    __builtin_memcpy(&r, reinterpret_cast<const unsigned char*>(va) + 8ull * i, 4);
    return r;
#else
    return __builtin_bit_cast(float, raw_b32(va, 8u * i));
#endif
}
// The four compact() dot8 operands of one 32-value A4 block are a pure bit
// permutation of the 16-byte U4 codes; compute them once when staging an
// activation tile so every consumer row only runs the weight unpack + dots.
struct Cmp4 { uint32_t x, y, z, w; };
V3_DEV Cmp4 q3_compact(U4 v) {
    return Cmp4{compact(v.x, v.y), compact(v.x >> 4, v.y >> 4),
                compact(v.z, v.w), compact(v.z >> 4, v.w >> 4)};
}
V3_DEV int q3_dot_c(uint32_t a, uint32_t b, uint32_t h, uint32_t c0, uint32_t c1,
                    uint32_t c2, uint32_t c3) {
    const uint32_t p = (a & 0x33333333u) | ((h << 2) & 0x44444444u);
    const uint32_t q = ((a >> 2) & 0x33333333u) | ((h << 1) & 0x44444444u);
    const uint32_t r = (b & 0x33333333u) | (h & 0x44444444u);
    const uint32_t s = ((b >> 2) & 0x33333333u) | ((h >> 1) & 0x44444444u);
    return dot8(s, c3, dot8(r, c2, dot8(q, c1, dot8(p, c0, 0))));
}
V3_DEV uint32_t raw_b16(uint64_t va, unsigned off) {
#ifdef VJ_CPU_EMU
    uint16_t r{};
    __builtin_memcpy(&r, reinterpret_cast<const unsigned char*>(va) + off, 2);
    return r;
#else
    const auto src = vj_w4_make_src(reinterpret_cast<const uint8_t*>(va));
    return __builtin_amdgcn_raw_buffer_load_b16(src, off, 0u, 3u);
#endif
}
// A Q3 block's four weight words are unpacked once and reused by every query
// in the group; the pre-compacted Cmp4 activation holds the four dot8 operands.
struct Q3W { uint32_t p, q, r, s; };
V3_DEV Q3W q3_unpack(U3 a) {
    return Q3W{(a[0] & 0x33333333u) | ((a[2] << 2) & 0x44444444u),
               ((a[0] >> 2) & 0x33333333u) | ((a[2] << 1) & 0x44444444u),
               (a[1] & 0x33333333u) | (a[2] & 0x44444444u),
               ((a[1] >> 2) & 0x33333333u) | ((a[2] >> 1) & 0x44444444u)};
}
V3_DEV int q3_dot_u(Q3W w, Cmp4 c) {
    return dot8(w.s, c.w, dot8(w.r, c.z, dot8(w.q, c.y, dot8(w.p, c.x, 0))));
}
V3_DEV int dot8x4_act(uint4 w, Cmp4 c) {
    return dot8(w.w, c.w, dot8(w.z, c.z, dot8(w.y, c.y, dot8(w.x, c.x, 0))));
}

V3_DEV float sum32(float z) {
    z += w4_xor_f<16>(z); z += w4_xor_f<8>(z); z += w4_xor_f<4>(z);
    z += w4_xor_f<2>(z); z += w4_xor_f<1>(z);
    return z;
}
template<unsigned Width> V3_DEV float sum_w(float v) {
#pragma unroll
    for (unsigned s = Width / 2; s; s >>= 1) v += __shfl_xor(v, s, Width);
    return v;
}
V3_DEV F4H madd(F4H w, F4H x, F4H a) {
    return {fmaf(w.x, x.x, a.x), fmaf(w.y, x.y, a.y), fmaf(w.z, x.z, a.z), fmaf(w.w, x.w, a.w)};
}
V3_DEV float madd_s(F4H w, F4H x, float a) {
    return fmaf(w.w, x.w, fmaf(w.z, x.z, fmaf(w.y, x.y, fmaf(w.x, x.x, a))));
}
V3_DEV F4H ld_f4(uint64_t a, unsigned i) {
    const U4 u = raw_b128(a, 16 * i);
    return F4H{__builtin_bit_cast(float, u.x), __builtin_bit_cast(float, u.y),
               __builtin_bit_cast(float, u.z), __builtin_bit_cast(float, u.w)};
}
V3_DEV F2H ld_f2(uint64_t a, unsigned i) {
    const uint64_t u = raw_b64(a, 8 * i);
    return F2H{__builtin_bit_cast(float, unsigned(u)), __builtin_bit_cast(float, unsigned(u >> 32))};
}
// ---------------------------------------------------------------------------
// 1. vj_dspark_f32_v3_batch: M-token weight-once Workgroup router prep.
// Workgroup rows are read once and reused for all batch tokens; quant WGs run
// alongside. Other F32 formats keep the exact V2 per-token body.
// ---------------------------------------------------------------------------
V3_DEV float decode_markov(int8_t q, float s) { return q == -128 ? -0.f : float(q) * s; }
#if !defined(VJ_MARKOV_CONF_ONLY) && !defined(VJ_MARKOV_TREE_ONLY)
V3_ENTRY void vj_dspark_f32_v3_batch(DraftBatchV3 b) {
    const auto a0 = b.get<vjdsparkstraight::F32Args>(0);
    if (a0.format == vjdsparkstraight::Workgroup && gridDim.y == 1) {
        __shared__ float part[5][4];
        const unsigned tid = threadIdx.x, lane = tid & 63u;
        const unsigned rows = a0.rows, cols = a0.cols;
        const unsigned qg = (cols + 255) / 256;
        if (blockIdx.x < rows) {
            const unsigned r = blockIdx.x;
            float acc[5] = {};
#pragma unroll 1
            for (unsigned c = tid; c < cols / 4; c += 256) {
                const F4H w = ld_f4(a0.w, r * (cols / 4) + c);
#pragma unroll
                for (unsigned q = 0; q < 5; ++q) if (q < b.n) {
                    const auto a = b.get<vjdsparkstraight::F32Args>(q);
                    const F4H xv = ld_f4(a.x, c);
                    acc[q] = madd_s(w, xv, acc[q]);
                    w4_sched_fence();
                }
            }
#pragma unroll
            for (unsigned q = 0; q < 5; ++q) if (q < b.n) {
                const float z = sum_w<64>(acc[q]);
                if (!lane) part[q][tid / 64] = z;
            }
            __syncthreads();
            if (!tid) {
#pragma unroll
                for (unsigned q = 0; q < 5; ++q) if (q < b.n) {
                    const auto a = b.get<vjdsparkstraight::F32Args>(q);
                    at<float>(a.y)[r] = part[q][0] + part[q][1] + part[q][2] + part[q][3];
                }
            }
            w4_drain_all();
            return;
        }
        const unsigned idx = blockIdx.x - rows, q = idx / qg, g = idx % qg;
        if (q >= b.n) return;
        const auto a = b.get<vjdsparkstraight::F32Args>(q);
        const unsigned blk = g * 8 + tid / 32;
        if (blk >= cols / 32) return;
        const float v = at<const float>(a.x)[blk * 32 + (tid & 31u)];
        if (a.q4) quant_v3<true>(v, blk, tid & 31u, a.q4, a.sc4);
        if (a.q8) quant_v3<false>(v, blk, tid & 31u, a.q8, a.sc8);
        w4_drain_all();
        return;
    }
    // Exact V2 per-token fallback (Serial / Wave64 / BF16).
    const auto a = b.get<vjdsparkstraight::F32Args>(blockIdx.y);
    const unsigned wg = blockIdx.x, tid = threadIdx.x, lane = tid & 63u;
    if (wg >= a.gemv_groups) {
        const unsigned blk = (wg - a.gemv_groups) * 8 + tid / 32;
        if (blk >= a.cols / 32) return;
        const float v = at<const float>(a.x)[blk * 32 + (tid & 31u)];
        if (a.q4) quant_v3<true>(v, blk, tid & 31u, a.q4, a.sc4);
        if (a.q8) quant_v3<false>(v, blk, tid & 31u, a.q8, a.sc8);
        w4_drain_all();
        return;
    }
    auto out = at<float>(a.y);
    if (a.format == vjdsparkstraight::Serial) {
        __shared__ float tile[8][257];
        const unsigned r = wg * 8 + tid;
        float acc = 0.f;
        for (unsigned c = 0; c < a.cols; c += 256) {
            const unsigned n = c + 256 <= a.cols ? 256u : a.cols - c;
            if (tid < n)
                for (unsigned j = 0; j < 8 && wg * 8 + j < a.rows; ++j)
                    tile[j][tid] = at<const float>(a.w)[uint64_t(wg * 8 + j) * a.cols + c + tid];
            __syncthreads();
            if (tid < 8 && r < a.rows)
                for (unsigned j = 0; j < n; ++j) acc = fmaf(tile[tid][j], at<const float>(a.x)[c+j], acc);
            __syncthreads();
        }
        if (tid < 8 && r < a.rows) out[r] = acc;
    } else if (a.format == vjdsparkstraight::Workgroup) {
        __shared__ float part[4];
        float acc = 0.f;
        for (unsigned c = tid; c < a.cols / 4; c += 256) {
            const F4H w = ld_f4(a.w, uint64_t(wg) * (a.cols / 4) + c);
            const F4H xv = ld_f4(a.x, c);
            acc = madd_s(w, xv, acc);
        }
        acc = sum_w<64>(acc);
        if (!lane) part[tid / 64] = acc;
        __syncthreads();
        if (!tid) out[wg] = part[0] + part[1] + part[2] + part[3];
    } else {
        const unsigned r = wg * 4 + tid / 64;
        if (r >= a.rows) return;
        float acc = 0.f;
        if (a.format == vjdsparkstraight::BF16) {
            for (unsigned c = lane; c < a.cols / 8; c += 64) {
                const U4 u = raw_b128(a.w, 16u * (uint64_t(r) * (a.cols / 8) + c));
                const F4H v0{as_f32(u.x << 16), as_f32(u.x & 0xffff0000u),
                             as_f32(u.y << 16), as_f32(u.y & 0xffff0000u)};
                const F4H v1{as_f32(u.z << 16), as_f32(u.z & 0xffff0000u),
                             as_f32(u.w << 16), as_f32(u.w & 0xffff0000u)};
                acc = madd_s(v0, ld_f4(a.x, 2 * c), acc);
                acc = madd_s(v1, ld_f4(a.x, 2 * c + 1), acc);
            }
        } else {
            for (unsigned c = lane; c < a.cols / 2; c += 64) {
                const F2H w = ld_f2(a.w, uint64_t(r) * (a.cols / 2) + c);
                const F2H x = ld_f2(a.x, c);
                acc = fmaf(w.y, x.y, fmaf(w.x, x.x, acc));
            }
        }
        acc = sum_w<64>(acc);
        if (!lane) out[r] = acc;
    }
    w4_drain_all();
}

// ---------------------------------------------------------------------------
// 2. MoE gate/up and down: register accumulators + 4-block weight prefetch.
// Exact V2 block order, route owner rule, and per-token FMA chain.
// ---------------------------------------------------------------------------
template <class T> V3_DEV unsigned routes(DraftBatchV3 b, unsigned owner, unsigned k, unsigned experts, unsigned& id) {
    return route_mask(b.n, owner, k, experts, id, [&](unsigned q) { return at<const unsigned>(b.get<T>(q).ids); });
}
V3_DEV void invalid_ids_v3(uint64_t ids, uint32_t k, uint32_t experts, uint64_t status) {
    if (blockIdx.x || threadIdx.x) return;
    for (unsigned j = 0; j < k; ++j) {
        const unsigned id = at<const uint32_t>(ids)[j];
        if (id >= experts && id != ~0u) {
            at<uint32_t>(status)[0] |= 1u;
            w4_drain_all();
            return;
        }
    }
}
template <bool Q3, class T, bool All = false>
V3_DEV void batch_dot_v3(DraftBatchV3 batch, unsigned mask, uint64_t w, uint64_t ws, unsigned cols,
                         unsigned r, float (&acc)[5]) {
    constexpr bool down = __is_same(T, vjdsparkstraight::DownArgs);
    const unsigned tid = threadIdx.x, lane = tid & 31u;
    const unsigned nb = cols / 32, steps = (nb + 31) / 32;
#pragma unroll
    for (unsigned q = 0; q < 5; ++q) acc[q] = 0.f;
    unsigned chunk = Q3 ? (r & 15u) % steps : 0;
#pragma unroll 1
    for (unsigned i = 0; i < steps; ++i) {
        const unsigned b = chunk * 32 + lane;
        if (++chunk == steps) chunk = 0;
        if (b >= nb) continue;
        U3 qw{};
        U4 sw{};
        unsigned dm;
        if constexpr (Q3) {
            qw = raw_b96(w, 12u * (r * nb + b));
            dm = at<const unsigned>(ws)[(r * nb + b) / 2];
        } else {
            sw = nt_load_u4(w, r * nb + b);
            dm = at<const uint16_t>(ws)[r * nb + b];
        }
#pragma unroll
        for (unsigned q = 0; q < 5; ++q) {
            if (q >= batch.n) continue;
            unsigned slot = 1;
            if constexpr (!All) {
                slot = (mask >> (4 * q)) & 15u;
                if (!slot) continue;
            }
            const auto a = batch.get<T>(q);
            uint64_t x, xs;
            if constexpr (down) {
                if constexpr (Q3) { x = a.eq + (slot - 1) * (cols / 2); xs = a.es + (slot - 1) * (cols / 4); }
                else { x = a.sq; xs = a.ss; }
            } else {
                x = a.x;
                xs = a.xs;
            }
            const U4 v = nt_load_u4(x, b);
            if constexpr (Q3) {
                const F2H sx = ld_f2(xs, b);
                int p = q3_block_dot(qw[0], qw[1], qw[2], v[0], v[1], v[2], v[3],
                                     [](unsigned ww, unsigned xx, int s) { return dot8(ww, xx, s); });
                acc[q] = fmaf(half(dm), sx.x * float(p) - half(dm >> 16) * sx.y, acc[q]);
            } else {
                acc[q] = fmaf(float(dot8x4_v3(sw, v)), half(dm) * at<const float>(xs)[2 * b], acc[q]);
            }
        }
    }
#pragma unroll
    for (unsigned q = 0; q < 5; ++q) if (q < batch.n) acc[q] = sum_w<32>(acc[q]);
}

// MoE gate/up: one WG owns 32 inter rows and both gate/up matrices.
//  * Routed Q3: each staged A4 activation is pre-compacted ONCE (q3_compact)
//    into a Cmp4 LDS tile, so every row only unpacks the weight (q3_unpack) and
//    runs four dot8 instead of recomputing four bit compactions per row.
//  * Shared W4: the packed nibble activation + scale float is staged in LDS.
// Both paths stream weights with raw buffer loads/16-bit scale words, keep the
// exact V2 per-lane rotated chunk order, merge gate/up into one block walk (two
// weight streams in flight, one activation read), and reduce with the exact
// 32-lane XOR tree via ds_swizzle.
struct GuShared { Cmp4 c[2][160]; F2H s[2][160]; float v[2][5][32]; };
template <bool Shared>
V3_DEV void gu_compute(DraftBatchV3 batch, const vjdsparkstraight::GateUpArgs& a, unsigned mask,
                       unsigned id, unsigned b, unsigned nb, unsigned nbd, unsigned steps,
                       unsigned tid, GuShared& sh) {
    using namespace vjdsparkstraight;
    Cmp4 (&s_c)[2][160] = sh.c;
    F2H (&s_s)[2][160] = sh.s;
    float (&v)[2][5][32] = sh.v;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const uint64_t g0 = Shared ? a.shared_gate : a.gate.w + uint64_t(id) * a.gate.expert_w_stride;
    const uint64_t s0 = Shared ? a.shared_gate_s : a.gate.ws + uint64_t(id) * a.gate.expert_s_stride;
    const uint64_t g1 = Shared ? a.shared_up : a.up.w + uint64_t(id) * a.up.expert_w_stride;
    const uint64_t s1 = Shared ? a.shared_up_s : a.up.ws + uint64_t(id) * a.up.expert_s_stride;
    unsigned nextq = 0u;
    while (nextq < batch.n) {
        unsigned gq0 = 0u, gq1 = 0u, gn = 0u;
        while (nextq < batch.n && gn < 2u) {
            const unsigned q = nextq++;
            const unsigned slot = Shared ? 1u : ((mask >> (4u * q)) & 15u);
            if (slot) { if (!gn) gq0 = q; else gq1 = q; ++gn; }
        }
        if (!gn) break;
        {
            const auto aq = batch.get<GateUpArgs>(gq0);
            for (unsigned i = tid; i < nbd; i += 256u) {
                const U4 vv = at<const U4>(aq.x)[i];
                s_c[0][i] = Shared ? Cmp4{vv.x, vv.y, vv.z, vv.w} : q3_compact(vv);
                s_s[0][i] = ld_f2(aq.xs, i);
            }
        }
        if (gn > 1u) {
            const auto aq = batch.get<GateUpArgs>(gq1);
            for (unsigned i = tid; i < nbd; i += 256u) {
                const U4 vv = at<const U4>(aq.x)[i];
                s_c[1][i] = Shared ? Cmp4{vv.x, vv.y, vv.z, vv.w} : q3_compact(vv);
                s_s[1][i] = ld_f2(aq.xs, i);
            }
        }
        __syncthreads();
#pragma unroll 1
        for (unsigned c = warp; c < 32u; c += 8u) {
            const unsigned r = b * 32u + c;
            float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
            unsigned chunk = Shared ? 0u : ((r & 15u) % steps);
#pragma unroll 1
            for (unsigned i = 0; i < steps; ++i) {
                const unsigned bk = chunk * 32u + lane;
                if (++chunk == steps) chunk = 0;
                if (bk >= nbd) continue;
                const unsigned gidx = r * nbd + bk;
                if constexpr (Shared) {
                    const auto wsrc0 = vj_w4_make_src(reinterpret_cast<const uint8_t*>(g0));
                    const auto wsrc1 = vj_w4_make_src(reinterpret_cast<const uint8_t*>(g1));
                    const auto ssrc0 = vj_w4_make_src(reinterpret_cast<const uint8_t*>(s0));
                    const auto ssrc1 = vj_w4_make_src(reinterpret_cast<const uint8_t*>(s1));
                    const uint4 wg = vj_w4_load_b128(wsrc0, 16u * gidx);
                    const uint4 wu = vj_w4_load_b128(wsrc1, 16u * gidx);
                    const float dg = half((uint16_t)vj_w4_load_b16(ssrc0, 2u * gidx));
                    const float du = half((uint16_t)vj_w4_load_b16(ssrc1, 2u * gidx));
                    {
                        const Cmp4 cx = s_c[0][bk];
                        const float sc = s_s[0][bk].x;
                        ag0 = fmaf(float(dot8x4_act(wg, cx)), dg * sc, ag0);
                        if (gn > 1u) {
                            const Cmp4 cy = s_c[1][bk];
                            const float sy = s_s[1][bk].x;
                            ag1 = fmaf(float(dot8x4_act(wg, cy)), dg * sy, ag1);
                        }
                    }
                    {
                        const Cmp4 cx = s_c[0][bk];
                        const float sc = s_s[0][bk].x;
                        au0 = fmaf(float(dot8x4_act(wu, cx)), du * sc, au0);
                        if (gn > 1u) {
                            const Cmp4 cy = s_c[1][bk];
                            const float sy = s_s[1][bk].x;
                            au1 = fmaf(float(dot8x4_act(wu, cy)), du * sy, au1);
                        }
                    }
                } else {
                    const U3 wg = raw_b96(g0, 12u * gidx);
                    const U3 wu = raw_b96(g1, 12u * gidx);
                    const unsigned dmg = raw_b32(s0, 4u * (gidx >> 1));
                    const unsigned dmu = raw_b32(s1, 4u * (gidx >> 1));
                    {
                        const Q3W pg = q3_unpack(wg);
                        const float d0 = half(dmg), d1 = half(dmg >> 16);
                        const Cmp4 cx = s_c[0][bk];
                        const F2H sc = s_s[0][bk];
                        ag0 = fmaf(d0, sc.x * float(q3_dot_u(pg, cx)) - d1 * sc.y, ag0);
                        if (gn > 1u) {
                            const Cmp4 cy = s_c[1][bk];
                            const F2H sy = s_s[1][bk];
                            ag1 = fmaf(d0, sy.x * float(q3_dot_u(pg, cy)) - d1 * sy.y, ag1);
                        }
                    }
                    {
                        const Q3W pu = q3_unpack(wu);
                        const float d0 = half(dmu), d1 = half(dmu >> 16);
                        const Cmp4 cx = s_c[0][bk];
                        const F2H sc = s_s[0][bk];
                        au0 = fmaf(d0, sc.x * float(q3_dot_u(pu, cx)) - d1 * sc.y, au0);
                        if (gn > 1u) {
                            const Cmp4 cy = s_c[1][bk];
                            const F2H sy = s_s[1][bk];
                            au1 = fmaf(d0, sy.x * float(q3_dot_u(pu, cy)) - d1 * sy.y, au1);
                        }
                    }
                }
            }
            const float zg0 = sum32(ag0), zu0 = sum32(au0);
            const float zg1 = (gn > 1u) ? sum32(ag1) : 0.f;
            const float zu1 = (gn > 1u) ? sum32(au1) : 0.f;
            if (!lane) {
                v[0][gq0][c] = zg0;
                v[1][gq0][c] = zu0;
                if (gn > 1u) { v[0][gq1][c] = zg1; v[1][gq1][c] = zu1; }
            }
        }
        __syncthreads();
    }
    const unsigned q = tid / 32u, slot = Shared ? 1u : ((mask >> (4u * q)) & 15u);
    if (q >= batch.n || !slot) return;
    const auto out = batch.get<GateUpArgs>(q);
    float g = v[0][q][lane], u = v[1][q][lane];
    if (a.limit > 0) {
        g = fminf(g, a.limit);
        u = fmaxf(-a.limit, fminf(u, a.limit));
    }
    quant_v3<true>((g / (1.f + v3_exp(-g))) * u, (slot - 1) * nb + b, lane,
                   Shared ? out.sq : out.eq, Shared ? out.ss : out.es);
    w4_drain_all();
}
V3_ENTRY void vj_dspark_moe_gu_v3_batch(DraftBatchV3 batch) {
    using namespace vjdsparkstraight;
    const auto a = batch.get<GateUpArgs>(0);
    const unsigned nb = a.inter / 32, owner = blockIdx.x / nb, b = blockIdx.x % nb, tid = threadIdx.x;
    const bool shared = owner == batch.n * a.top_k;
    if (!blockIdx.x && !tid)
        for (unsigned q = 0; q < batch.n; ++q)
            invalid_ids_v3(batch.get<GateUpArgs>(q).ids, a.top_k, a.experts, a.status);
    unsigned id = 0;
    const unsigned mask = shared ? 0x11111u : routes<GateUpArgs>(batch, owner, a.top_k, a.experts, id);
    if (!mask) return;
    const unsigned nbd = a.dim / 32;  // K blocks of 32 activation weights
    if (nbd > 160u || !nbd) {  // DS41 hidden is 5120 (160 blocks); fail loud instead of overrunning LDS
        if (!blockIdx.x && !tid) at<unsigned>(a.status)[0] |= 1u;
        return;
    }
    const unsigned steps = (nbd + 31) / 32;
    __shared__ GuShared sh;
    if (shared) gu_compute<true>(batch, a, mask, id, b, nb, nbd, steps, tid, sh);
    else gu_compute<false>(batch, a, mask, id, b, nb, nbd, steps, tid, sh);
}

// ---------------------------------------------------------------------------
// Down: one WG owns 8 output rows. Every route slot (q, j) walks the exact V2
// (q, j) order: its A4 activation is pre-compacted once in a double-buffered
// LDS tile (one barrier per slot) and reused by all 8 warp rows, whose 32
// lanes each own one K block with the exact V2 chunk stagger, FMA chain and
// 32-lane XOR reduction. The shared W4 expert folds directly into each
// query's weighted chain, so no per-slot partial LDS is needed.
// ---------------------------------------------------------------------------
V3_DEV float down_routed_row(const vjdsparkstraight::DownArgs& a, unsigned id, unsigned nbi,
                             unsigned steps, unsigned rr, unsigned lane, const uint4* scode,
                             const F2H* ssc) {
    const uint64_t w = a.down.w + uint64_t(id) * a.down.expert_w_stride;
    const uint64_t ws = a.down.ws + uint64_t(id) * a.down.expert_s_stride;
    const unsigned rbase = rr * nbi;
    float acc = 0.f;
    if (steps == 1u) {
        if (lane < nbi) {
            const unsigned g = rbase + lane;
            const U3 qw = raw_b96(w, 12u * g);
            const unsigned dm = raw_b32(ws, 4u * (g / 2u));
            const uint4 c = scode[lane];
            const int p = q3_dot_c(qw[0], qw[1], qw[2], c.x, c.y, c.z, c.w);
            const F2H sx = ssc[lane];
            acc = fmaf(half(dm), sx.x * float(p) - half(dm >> 16) * sx.y, acc);
        }
    } else {
        unsigned chunk = rr & 15u;
        if (steps == 2u) chunk &= 1u;
        else while (chunk >= steps) chunk -= steps;
#pragma unroll 1
        for (unsigned i = 0; i < steps; ++i) {
            const unsigned bk = chunk * 32u + lane;
            if (++chunk == steps) chunk = 0;
            if (bk >= nbi) continue;
            const unsigned g = rbase + bk;
            const U3 qw = raw_b96(w, 12u * g);
            const unsigned dm = raw_b32(ws, 4u * (g / 2u));
            const uint4 c = scode[bk];
            const int p = q3_dot_c(qw[0], qw[1], qw[2], c.x, c.y, c.z, c.w);
            const F2H sx = ssc[bk];
            acc = fmaf(half(dm), sx.x * float(p) - half(dm >> 16) * sx.y, acc);
        }
    }
    return sum32(acc);
}
V3_ENTRY8 void vj_dspark_moe_down_v3_batch(DraftBatchV3 batch) {
    using namespace vjdsparkstraight;
    const auto a = batch.get<DownArgs>(0);
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid & 31u;
    const unsigned r = blockIdx.x * 8 + warp;
    const bool row_ok = r < a.dim;
    const unsigned rr = row_ok ? r : 0u;
    const unsigned nbi = a.inter / 32;
    const unsigned n = batch.n, k = a.top_k;
    if (nbi > 72u || !nbi) {
        if (!blockIdx.x && !tid) at<unsigned>(a.status)[0] |= 1u;
        return;
    }
    const unsigned steps = (nbi + 31u) / 32u;
    __shared__ uint4 s_code[2][72];
    __shared__ F2H s_sc[2][72];
    __shared__ float s_sh[5][8];
    // Shared W4 expert: stream the shared weight row once and fold all n
    // queries into per-row sums (compile-time token index, then the LDS
    // handoff to the routed (q, j) walk). Exact V2 lane/chunk order.
    {
        float sh[5];
#pragma unroll
        for (unsigned t = 0; t < 5; ++t) sh[t] = 0.f;
        const uint64_t sw = a.shared_down, sws = a.shared_down_s;
        const unsigned rbase = rr * nbi;
#pragma unroll 1
        for (unsigned i = 0; i < steps; ++i) {
            const unsigned b = i * 32u + lane;
            if (b >= nbi) break;
            const unsigned g = rbase + b;
            const U4 wv = nt_load_u4(sw, g);
            const float wsc = half(uint16_t(at<const uint16_t>(sws)[g]));
#pragma unroll
            for (unsigned t = 0; t < 5; ++t) if (t < n) {
                const auto aqt = batch.get<DownArgs>(t);
                const U4 v = nt_load_u4(aqt.sq, b);
                sh[t] = fmaf(float(dot8x4_v3(wv, v)), wsc * at<const float>(aqt.ss)[2u * b], sh[t]);
            }
        }
#pragma unroll
        for (unsigned t = 0; t < 5; ++t) if (t < n) {
            const float zz = sum32(sh[t]);
            if (!lane) s_sh[t][warp] = zz;
        }
    }
    __syncthreads();
    unsigned parity = 0u;
#pragma unroll 1
    for (unsigned q = 0; q < n; ++q) {
        const auto aq = batch.get<DownArgs>(q);
        float z = 0.f;
#pragma unroll 1
        for (unsigned j = 0; j < k; ++j) {
            const unsigned id = at<const unsigned>(aq.ids)[j];
            float part = 0.f;
            if (id < a.experts) {
                const uint64_t x = aq.eq + uint64_t(j) * (uint64_t(a.inter) / 2u);
                const uint64_t xs = aq.es + uint64_t(j) * (uint64_t(a.inter) / 4u);
                if (tid < nbi) {
                    const Cmp4 c = q3_compact(at<const U4>(x)[tid]);
                    s_code[parity][tid] = uint4{c.x, c.y, c.z, c.w};
                    s_sc[parity][tid] = ld_f2(xs, tid);
                }
                __syncthreads();
                part = down_routed_row(a, id, nbi, steps, rr, lane, s_code[parity], s_sc[parity]);
                parity ^= 1u;
            }
            z = fmaf(at<const float>(aq.weights)[j], part, z);
        }
        if (row_ok && !lane) at<float>(aq.y)[r] = z + s_sh[q][warp];
    }
    w4_drain_all();
}

// ---------------------------------------------------------------------------
// 3. Dense W4A4 tile (exact V2 arithmetic). All M tokens share one 64-block
// LDS stage (2 h-blocks per lane, matching the V2 ascending block order), the
// token index is compile-time per instantiation, staging spreads one token
// per 64-lane wave, and the three plane loads are issued together before the
// fully-unrolled token dots. The 6.4 KiB tile and <=32 VGPR target 8-wave
// occupancy instead of 6. Per-lane block order, FMA chain and 32-lane XOR
// reduction match V2 bit-for-bit.
// ---------------------------------------------------------------------------
struct TileV3 { uint4 x[5][64]; float xs[5][64]; float zt[5][8]; };
template<unsigned M>
V3_DEV void tile_v3_body(const vjdsparkstraight::DenseArgs& a, TileV3& s, unsigned rpg) {
    const unsigned tid = threadIdx.x, sub = tid / 32, lane = tid % 32;
    const unsigned row = blockIdx.x * rpg + sub, nb = a.cols / 32;
    const auto w = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.w));
    const auto ws = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.ws));
    float acc[M] = {};
#pragma unroll 1
    for (unsigned base = 0; base < nb; base += 64u) {
        if (base) __syncthreads();
        const unsigned j = tid & 63u, grp = tid >> 6;
        if (base + j < nb) {
            auto stg = [&](unsigned t, uint64_t rx, uint64_t rxs) {
                const U4 vv = raw_b128(rx, 16u * (base + j));
                s.x[t][j] = uint4{vv.x, vv.y, vv.z, vv.w};
                s.xs[t][j] = scale_at_v3(rxs, base + j);
            };
            if (grp == 0u) {
                if (a.m > 0u) { const auto& in0 = a.row[0]; stg(0u, in0.x, in0.xs); }
                if (M > 4u && a.m > 4u) { const auto& in4 = a.row[4]; stg(4u, in4.x, in4.xs); }
            } else if (grp == 1u) {
                if (a.m > 1u) { const auto& in1 = a.row[1]; stg(1u, in1.x, in1.xs); }
            } else if (grp == 2u) {
                if (M > 2u && a.m > 2u) { const auto& in2 = a.row[2]; stg(2u, in2.x, in2.xs); }
            } else {
                if (M > 3u && a.m > 3u) { const auto& in3 = a.row[3]; stg(3u, in3.x, in3.xs); }
            }
        }
        __syncthreads();
        if (row >= a.rows) continue;
        uint4 wt[2]; unsigned scw[2];
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const unsigned jh = base + lane + 32u * h;
            const unsigned b = jh < nb ? row * nb + jh : 0u;
            wt[h] = vj_w4_load_b128(w, 16u * b);
            scw[h] = vj_w4_load_b16(ws, 2u * b);
        }
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            if (base + lane + 32u * h >= nb) continue;
            const uint4 u = wt[h];
            const unsigned jl = lane + 32u * h;
            const float d = w4_f16_to_f32((uint16_t)scw[h]);
#pragma unroll
            for (unsigned t = 0; t < M; ++t) {
                const uint4 v = s.x[t][jl];
                int p = dot8(u.x, v.x, 0);
                p = dot8(u.y, v.y, p);
                p = dot8(u.z, v.z, p);
                p = dot8(u.w, v.w, p);
                acc[t] = fmaf(float(p), d * s.xs[t][jl], acc[t]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < M; ++t) if (t < a.m) {
        const float z = sum32(acc[t]);
        if (!lane && row < a.rows) at<float>(a.row[t].y)[row] = z;
    }
    w4_drain_all();
}
V3_ENTRY void vj_dspark_tile_w4a4_v3(vjdsparkstraight::DenseArgs a) {
    __shared__ TileV3 s;
    if (a.m <= 3) tile_v3_body<3>(a, s, 8);
    else tile_v3_body<5>(a, s, 8);
}

// ---------------------------------------------------------------------------
// 4. vj_dspark_qb_store_v3: dense W4A4 tile rows + independent KV block-store rows.
// ---------------------------------------------------------------------------
V3_DEV void block_store_row(const vjdsparkattn::BlockStoreArgs& a, unsigned row) {
    const unsigned tid = threadIdx.x;
    if (row >= a.rows || row >= vjdsparkattn::kMaxQueries || tid >= 128u) return;
    float x[4];
    float amax = vj_csa::rope_ring_load<false>(a.kv[row], a.table, a.pos + 1u + row, tid, x);
#pragma unroll
    for (unsigned mask = 1; mask < 8u; mask <<= 1) {
        const float m = __shfl_xor(amax, mask, 64);
        amax = m > amax ? m : amax;
    }
    vj_csa::rope_ring_store(a.block + 528ull * row, tid, x, amax);
}
V3_ENTRY7 void vj_dspark_qb_store_v3(QbStoreV3Args a) {
    __shared__ TileV3 s;
    const unsigned dense_wgs = (a.d.rows + 7) / 8;
    if (blockIdx.x < dense_wgs) {
        if (a.d.m <= 3) tile_v3_body<3>(a.d, s, 8);
        else tile_v3_body<5>(a.d, s, 8);
        return;
    }
    block_store_row(a.s, blockIdx.x - dense_wgs);
    w4_drain_all();
}

// ---------------------------------------------------------------------------
// 5. ob W4A4 tile + HC post epilogue (per-element operands match hc_post_lane).
// The tile body shares the exact V2 arithmetic; the epilogue runs four lanes
// per row (one per residual stream) with the identical per-element operand and
// addition order, and a single block barrier separates all residual loads from
// the four-strided stores.
// ---------------------------------------------------------------------------
template<unsigned M>
V3_DEV void ob_hc_body(const ObHcPostV3Args& a, TileV3& s) {
    const unsigned tid = threadIdx.x, sub = tid / 32, lane = tid % 32;
    const unsigned row = blockIdx.x * 8 + sub, nb = a.cols / 32;
    const auto w = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.w));
    const auto ws = vj_w4_make_src(reinterpret_cast<const uint8_t*>(a.ws));
    float acc[M] = {};
#pragma unroll 1
    for (unsigned base = 0; base < nb; base += 64u) {
        if (base) __syncthreads();
        const unsigned j = tid & 63u, grp = tid >> 6;
        if (base + j < nb) {
            auto stg = [&](unsigned t, uint64_t rx, uint64_t rxs) {
                const U4 vv = raw_b128(rx, 16u * (base + j));
                s.x[t][j] = uint4{vv.x, vv.y, vv.z, vv.w};
                s.xs[t][j] = scale_at_v3(rxs, base + j);
            };
            if (grp == 0u) {
                if (a.m > 0u) { const auto& in0 = a.row[0]; stg(0u, in0.x, in0.xs); }
                if (M > 4u && a.m > 4u) { const auto& in4 = a.row[4]; stg(4u, in4.x, in4.xs); }
            } else if (grp == 1u) {
                if (a.m > 1u) { const auto& in1 = a.row[1]; stg(1u, in1.x, in1.xs); }
            } else if (grp == 2u) {
                if (M > 2u && a.m > 2u) { const auto& in2 = a.row[2]; stg(2u, in2.x, in2.xs); }
            } else {
                if (M > 3u && a.m > 3u) { const auto& in3 = a.row[3]; stg(3u, in3.x, in3.xs); }
            }
        }
        __syncthreads();
        if (row >= a.rows) continue;
        uint4 wt[2]; unsigned scw[2];
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const unsigned jh = base + lane + 32u * h;
            const unsigned b = jh < nb ? row * nb + jh : 0u;
            wt[h] = vj_w4_load_b128(w, 16u * b);
            scw[h] = vj_w4_load_b16(ws, 2u * b);
        }
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            if (base + lane + 32u * h >= nb) continue;
            const uint4 u = wt[h];
            const unsigned jl = lane + 32u * h;
            const float d = w4_f16_to_f32((uint16_t)scw[h]);
#pragma unroll
            for (unsigned t = 0; t < M; ++t) {
                const uint4 v = s.x[t][jl];
                int p = dot8(u.x, v.x, 0);
                p = dot8(u.y, v.y, p);
                p = dot8(u.z, v.z, p);
                p = dot8(u.w, v.w, p);
                acc[t] = fmaf(float(p), d * s.xs[t][jl], acc[t]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < M; ++t) {
        const float z = sum32(acc[t]);
        if (!lane) s.zt[t][sub] = z;
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned t = 0; t < a.m; ++t) {
        const float z = s.zt[t][sub];
        const bool wr = row < a.rows && lane < 4u;
        float outv = 0.f;
        if (wr) {
            const auto& rt = a.row[t];
            const auto base_out = at<float>(rt.res);
            const float x = base_out[row];
            const float y = base_out[row + a.rows];
            const float z3 = base_out[row + 2u * a.rows];
            const float w4v = base_out[row + 3u * a.rows];
            const auto c = at<const float>(rt.comb);
            const auto p = at<const float>(rt.post);
            float q = c[lane] * x + c[4u + lane] * y;
            q += c[8u + lane] * z3;
            q += c[12u + lane] * w4v;
            outv = p[lane] * z + q;
        }
        __syncthreads();
        if (wr) at<float>(a.row[t].res)[row + lane * a.rows] = outv;
    }
    w4_drain_all();
}
V3_ENTRY7 void vj_dspark_ob_hcpost_v3(ObHcPostV3Args a) {
    __shared__ TileV3 s;
    if (a.m <= 3) ob_hc_body<3>(a, s);
    else ob_hc_body<5>(a, s);
}

// ---------------------------------------------------------------------------
// 6. Attention V3 (warp-waved, WG-shared LDS row decode): the four 64-lane
// waves of a WG are distinct (query, head) pairs that read the same KV rows,
// so each 512-element FP8/E8M0 row is decoded ONCE per WG into a double-buffered
// 2x2 KiB LDS tile (s_kv[2][8][64]) while the next row's raw bytes are
// prefetched. Each wave keeps the exact per-query arithmetic tree: the
// 256-element dot via the two in-lane levels plus the 64-lane XOR reduction
// (s=32,16,8,4,2,1; xor32 via ds_bpermute, xor16..1 via ds_swizzle), online
// softmax updates in row order, forward q tail rope in registers and inverse o
// tail rope on the final store. sincosf is evaluated once per wave and reused
// by both rope tails (identical angle expression).
// ---------------------------------------------------------------------------
V3_DEV float decode_scale(unsigned e) {
    const float scale = e ? as_f32(e << 23) : 0x1p-127f;
    return scale * 256.f;
}
V3_DEV float wave_xor32(float v, unsigned idx) {
#ifdef VJ_CPU_EMU
    (void)idx;
    return __shfl_xor(v, 32, 64);
#else
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(idx, __builtin_bit_cast(int, v)));
#endif
}
V3_ENTRY void vj_dspark_attention_v3_batch(AttentionBatchV3Args a) {
    // Keep the proven 2-D launch geometry: gridDim.x = heads, gridDim.y =
    // (queries + 1) / 2. Pack the four 64-lane waves across the whole grid so
    // no wave sits idle when heads*queries is not a multiple of 4.
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 6, lane = tid & 63u;
    const unsigned gxy = gridDim.x * gridDim.y;
    const unsigned base_slot = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned pairs = a.heads * a.queries;
    if (base_slot >= pairs) return;
    const unsigned slot = wave * gxy + base_slot;
    const bool active = slot < pairs;
    const unsigned sidx = active ? slot : base_slot;
    const unsigned qidx = sidx / a.heads;
    const unsigned head = sidx % a.heads;
    const unsigned count = (a.pos + 1 < 128u ? a.pos + 1 : 128u);
    const unsigned total = count + a.block_rows;
    const auto sinks = at<const float>(a.sinks);
    const auto tab = at<const float>(a.rope_table);
    const unsigned t0 = lane, t1 = lane + 64u, t2 = lane + 128u, t3 = lane + 192u;
    // Cooperative row decode: thread tid decodes value tid (slot tid>>6) and
    // value tid+256 (slot (tid>>6)+4); the exponent byte for i is at 512+i/32.
    const unsigned i0 = tid, i1 = tid + 256u, e0b = 512u + (tid >> 5);
    __shared__ float s_kv[2][8][64];
    __shared__ float s_lut[256];      // FP8 sign-magnitude byte -> fp32 value
    s_lut[tid] = half((uint16_t)(((tid & 128u) << 8) | ((tid & 127u) << 7)));
    __syncthreads();
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
    float m = 0.f, den = 1.f;
    float ox0 = 0.f, ox1 = 0.f, ox2 = 0.f, ox3 = 0.f;
    float oy0 = 0.f, oy1 = 0.f, oy2 = 0.f, oy3 = 0.f;
    if (active) {
        const auto qp = at<const float>(a.query[qidx].q) + head * 512;
        q0 = qp[t0]; q1 = qp[t1]; q2 = qp[t2]; q3 = qp[t3];
        r0 = qp[t0 + 256u]; r1 = qp[t1 + 256u]; r2 = qp[t2 + 256u]; r3 = qp[t3 + 256u];
        m = sinks[head];
        float sp, cp;
        vj_csa::sincosf_local(float(a.pos + 1u + qidx) * tab[lane >> 1], &sp, &cp);
        const float other = w4_xor_f<1>(r3);
        const float sr = (a.rope_sign_q < 0) ? -sp : sp;
        r3 = (lane & 1u) ? other * sr + r3 * cp : r3 * cp - other * sr;
    }
    uint32_t pc0 = 0, pc1 = 0, pe0 = 0, pe1 = 0;
    const uint64_t wbase = a.window, bbase = a.block;
    // Issue the raw code/exponent bytes for one KV row (coalesced 1 B/lane).
    auto issue_row = [&](uint64_t rva) {
        const auto rp = at<const uint8_t>(rva);
        pc0 = rp[i0]; pc1 = rp[i1]; pe0 = rp[e0b]; pe1 = rp[e0b + 8u];
    };
    auto store_row = [&](unsigned buf) {
        s_kv[buf][wave][lane] = s_lut[pc0] * decode_scale(pe0);
        s_kv[buf][wave + 4u][lane] = s_lut[pc1] * decode_scale(pe1);
    };
    issue_row(wbase);
    store_row(0u);
    __syncthreads();
    uint64_t rnext = (count == 1u) ? bbase : wbase + 528ull;
#pragma unroll 1
    for (unsigned j = 0; j < total; ++j) {
        const unsigned cur = j & 1u, nxt = cur ^ 1u;
        if (j + 1u < total) issue_row(rnext);
        if (active) {
            const float k0 = s_kv[cur][0][lane], k1 = s_kv[cur][1][lane];
            const float k2 = s_kv[cur][2][lane], k3 = s_kv[cur][3][lane];
            const float l0 = s_kv[cur][4][lane], l1 = s_kv[cur][5][lane];
            const float l2 = s_kv[cur][6][lane], l3 = s_kv[cur][7][lane];
            const float d0 = q0 * k0 + r0 * l0;
            const float d1 = q1 * k1 + r1 * l1;
            const float d2 = q2 * k2 + r2 * l2;
            const float d3 = q3 * k3 + r3 * l3;
            // Exact 256-element reduction tree: in-lane levels s=128,64 then
            // the six 64-lane XOR levels s=32..1. Lane 0 walks the same operand
            // order as the reference LDS loop; xor swaps are commutative.
            float g = (d0 + d2) + (d1 + d3);
            g += wave_xor32(g, (lane ^ 32u) << 2);
            g += w4_xor_f<16>(g);
            g += w4_xor_f<8>(g);
            g += w4_xor_f<4>(g);
            g += w4_xor_f<2>(g);
            g += w4_xor_f<1>(g);
            const float score = g * a.scale;
            const float top = fmaxf(m, score), b = v3_exp(m - top), p = v3_exp(score - top);
            den = den * b + p;
            ox0 = ox0 * b + k0 * p; ox1 = ox1 * b + k1 * p; ox2 = ox2 * b + k2 * p; ox3 = ox3 * b + k3 * p;
            oy0 = oy0 * b + l0 * p; oy1 = oy1 * b + l1 * p; oy2 = oy2 * b + l2 * p; oy3 = oy3 * b + l3 * p;
            m = top;
        }
        if (j + 1u < total) store_row(nxt);
        __syncthreads();
        const uint64_t rcur = rnext;
        rnext = (j + 2u == count) ? bbase : rcur + 528ull;
    }
    if (!active) return;
    auto out = at<float>(a.query[qidx].out) + head * 512;
    out[t0] = ox0 / den; out[t1] = ox1 / den; out[t2] = ox2 / den; out[t3] = ox3 / den;
    float y0 = oy0 / den, y1 = oy1 / den, y2 = oy2 / den, y3 = oy3 / den;
    out[t0 + 256u] = y0; out[t1 + 256u] = y1; out[t2 + 256u] = y2;
    // Tail inverse rope on dims 448..511 (= y3). Paired lanes rotate the pair.
    {
        float sp, cp;
        vj_csa::sincosf_local(float(a.pos + 1u + qidx) * tab[lane >> 1], &sp, &cp);
        const float other = w4_xor_f<1>(y3);
        const float sr = (a.rope_sign_o < 0) ? -sp : sp;
        y3 = (lane & 1u) ? other * sr + y3 * cp : y3 * cp - other * sr;
    }
    out[t3 + 256u] = y3;
    w4_drain_all();
}

// ---------------------------------------------------------------------------
// 7. Single-launch Markov step: embed lookup + bias GEMV + tropical argmax.
// Bias rows follow vj_dspark_markov_v2's exact wave64 tree; each WG folds its
// four rows against the base logits, publishes a partial, and the last arriving
// WG folds all partials, updates the TP mailbox and writes the next token.
// ---------------------------------------------------------------------------
#endif // !VJ_MARKOV_CONF_ONLY
V3_DEV void wave_best_v3(float& v, unsigned& id) {
#pragma unroll
    for (unsigned s = 32; s; s >>= 1) {
        const float other = __shfl_xor(v, s, 64);
        unsigned token = id;
        v3_shfl_xor_u(token, s);
        head_merge(v, id, other, token);
    }
}
#if defined(VJ_MARKOV_CONF_ONLY) || defined(VJ_CPU_EMU) || defined(VJ_MARKOV_TREE_ONLY)
template<bool Fused>
V3_DEV void markov_body(const MarkovStepV3Args& a) {
#else
V3_ENTRY void vj_dspark_markov_step_v3(MarkovStepV3Args a) {
    constexpr bool Fused = false;
#endif
    const unsigned tid = threadIdx.x, lane = tid & 63u;
    const unsigned group = tid / 64;
    const unsigned nwg = gridDim.x - unsigned(Fused);
    const unsigned wg = blockIdx.x - unsigned(Fused);
    const unsigned rows = a.rows, cols = Fused ? 256u : a.cols;
    // Embedding row: id from &$did{step}. Write me_out once. Stage the small
    // embedding row in LDS so the four row groups reuse it instead of
    // re-streaming it from global memory on every row.
    const unsigned tok = at<const uint32_t>(a.token_id_ptr)[0];
    __shared__ float sv[4];
    __shared__ unsigned sid[4], last;
    __shared__ float semb[Fused ? 1 : 1024];
    const bool staged = !Fused && cols <= 1024u;
    // Rank 256: retain both pairs across the entire strided row walk.
    F2H pair[2]{};
    if constexpr (Fused) {
        if (tok < a.vocab) {
            const uint64_t row = a.table + 1024ull * tok;
            pair[0] = ld_f2(row, lane);
            pair[1] = ld_f2(row, lane + 64u);
        }
    }
    if (staged) {
        const auto table = at<const float>(a.table) + (tok < a.vocab ? uint64_t(tok) * cols : 0ull);
        for (unsigned i = tid; i < cols; i += 256u)
            semb[i] = tok < a.vocab ? table[i] : 0.f;
        __syncthreads();
    }
    if (!Fused && wg == 0) {
        if (staged) {
            for (unsigned i = tid; i < cols; i += 256u) at<float>(a.me_out)[i] = semb[i];
        } else {
            for (unsigned i = tid; i < cols; i += 256u)
                at<float>(a.me_out)[i] = tok < a.vocab ? at<const float>(a.table)[uint64_t(tok) * cols + i] : 0.f;
        }
    }
    // Each 64-lane group walks a strided slice of output rows (grid is capped
    // on the host so the arrival counter stays small); head_merge is a total
    // order, so folding rows into one winner per group is order-independent
    // and each row keeps the exact V2 wave64 bias/argmax arithmetic.
    const unsigned g0 = wg * 4u + group, gstride = nwg * 4u;
    float bv = -INFINITY;
    unsigned bi = ~0u;
    const unsigned ncol2 = cols / 2;
#pragma unroll 1
    for (unsigned r = g0; r < rows; r += gstride) {
        float z = 0.f;
        for (unsigned j = lane; j < ncol2; j += 64) {
            const unsigned idx = r * ncol2 + j;
            float wx, wy;
            if (a.format == vjdsparkstraight::BF16) {
                const unsigned u = at<const uint32_t>(a.w)[idx];
                wx = as_f32(u << 16); wy = as_f32(u & 0xffff0000u);
            } else if (a.format == vjdsparkv2::kQ8Exact) {
                const unsigned q = at<const uint16_t>(a.w)[idx];
                const float sc = at<const float>(a.w + uint64_t(rows) * cols)[idx / 16];
                wx = decode_markov(int8_t(q), sc);
                wy = decode_markov(int8_t(q >> 8), sc);
            } else {
                const F2H w2 = ld_f2(a.w, idx);
                wx = w2.x; wy = w2.y;
            }
            float x, y;
            if constexpr (Fused) { x = pair[j / 64].x; y = pair[j / 64].y; }
            else if (staged) { x = semb[2 * j]; y = semb[2 * j + 1]; }
            else if (tok < a.vocab) {
                const auto emb = at<const float>(a.table) + uint64_t(tok) * cols + 2 * j;
                x = emb[0]; y = emb[1];
            } else { x = 0.f; y = 0.f; }
            z = fmaf(wy, y, fmaf(wx, x, z));
        }
        z = sum32(z + __shfl_xor(z, 32, 64));
        if (!lane) {
            if (a.bias_out) at<float>(a.bias_out)[r] = z;
            const float score = at<const float>(a.base_x)[r] + z;
            unsigned id = a.rowmap ? at<const unsigned>(a.rowmap)[r] : a.row0 + r;
            head_merge(bv, bi, score, id);
        }
    }
    // Reduce the four row groups of this WG.
    if (lane == 0) {
        sv[group] = bv; sid[group] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float v = -INFINITY; unsigned id = ~0u;
        for (unsigned j = 0; j < 4; ++j) head_merge(v, id, sv[j], sid[j]);
        // Write 8-byte partial record (float bits, id) as two u32.
        at<unsigned>(a.part)[2 * wg] = as_u32(v);
        at<unsigned>(a.part)[2 * wg + 1] = id;
        last = v3_atomic_add(at<unsigned>(a.counter), 1u) + 1u == nwg;
    }
    __syncthreads();
    if (!last) return;
    // Only the last arriving WG reads the distributed partials. No WG waits for an unscheduled WG.
    float v = -INFINITY;
    unsigned id = ~0u;
    for (unsigned p = tid; p < nwg; p += 256) {
        const uint64_t pr = raw_b64(a.part, 8u * p);
        head_merge(v, id, as_f32(unsigned(pr)), unsigned(pr >> 32));
    }
    wave_best_v3(v, id);
    if (!lane) { sv[group] = v; sid[group] = id; }
    __syncthreads();
    if (tid == 0) {
        for (unsigned j = 1; j < 4; ++j) head_merge(v, id, sv[j], sid[j]);
        v3_reset(at<unsigned>(a.counter));
#ifndef VJ_CPU_EMU
        if (a.tp_n > 1) {
            // Same epoch-striped payload and fences as vjds41head::publish_pair /
            // wait_and_fold, using the inline V3 arguments (no private HeadArgs copy).
            const unsigned epoch = a.epoch, me = a.me;
            const uint64_t off = (uint64_t((epoch & 1u) * a.tp_n) + me) * 8ull;
            for (unsigned c = 0; c < a.tp_n; ++c) {
                const uint64_t dst = a.peer_pair[c] + off;
                vegajet::bar0::store_nt4(dst, as_u32(v));
                vegajet::bar0::store_nt4(dst + 4ull, id);
            }
            vegajet::bar0::drain_own_stores();
            __threadfence_system();
            for (unsigned c = 0; c < a.tp_n; ++c)
                vegajet::bar0::store_nt4(a.peer_flag[c] + uint64_t(me) * 4ull, epoch);
            vegajet::bar0::drain_own_stores();
            const uint64_t t0 = vegajet::vmar::ar_clock();
            bool ready = true;
            for (unsigned c = 0; c < a.tp_n && ready; ++c) {
                const uint64_t flag = a.peer_flag[me] + uint64_t(c) * 4ull;
                for (unsigned spin = 0;; ++spin) {
                    const unsigned seen = vegajet::bar0::load_nt4(flag);
                    if (int32_t(seen - epoch) >= 0) break;
                    if (vegajet::vmar::ar_clock() - t0 >= kTimeoutTicks ||
                        ((spin & 63u) == 63u && abort_requested(a.status))) {
                        note_timeout(a.status, vegajet::vmar::kSiteHeadPeer, c, epoch, seen);
                        ready = false;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            id = ~0u;
            if (ready) {
                __threadfence_system();
                const uint64_t rx = a.peer_pair[me] + uint64_t(epoch & 1u) * a.tp_n * 8ull;
                v = -INFINITY;
                for (unsigned c = 0; c < a.tp_n; ++c) {
                    const auto score = vegajet::bar0::load_nt4(rx + uint64_t(c) * 8ull);
                    const auto token = vegajet::bar0::load_nt4(rx + uint64_t(c) * 8ull + 4ull);
                    head_merge(v, id, as_f32(score), token);
                }
            }
        }
        // A timeout must not leave a valid-looking stale token in the packed readback.
        vegajet::bar0::store_nt4(a.out_next, id);
        vegajet::bar0::drain_own_stores();
#else
        at<unsigned>(a.out_next)[0] = id;
#endif
    }
}
#ifdef VJ_CPU_EMU
V3_ENTRY void vj_dspark_markov_step_v3(MarkovStepV3Args a) { markov_body<false>(a); }
#endif
#if defined(VJ_MARKOV_CONF_ONLY) || defined(VJ_CPU_EMU)
V3_ENTRY void vj_dspark_markov_conf(MarkovConfArgs b) {
    if (blockIdx.x) { markov_body<true>(b.step); return; }
    // Independent first WG: read the same token directly, never wait on another
    // WG. Keep the 256-lane confidence FMA sequence and descending LDS tree.
    const unsigned i = threadIdx.x, tok = at<const unsigned>(b.step.token_id_ptr)[0];
    const float e = tok < b.step.vocab ? at<const float>(b.step.table)[256ull * tok + i] : 0.f;
    at<float>(b.step.me_out)[i] = e;
    float v = 0.f;
    for (unsigned j = i; j < b.dim; j += 256)
        v = fmaf(at<const float>(b.hidden)[j], at<const float>(b.weight)[j], v);
    __shared__ float sums[256];
    sums[i] = fmaf(e, at<const float>(b.weight)[b.dim + i], v);
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (i < s) sums[i] += sums[i + s];
        __syncthreads();
    }
    if (!i) at<float>(b.confidence)[0] = sums[0];
    w4_drain_all();
}
#endif
#if defined(VJ_MARKOV_TREE_ONLY) || (defined(VJ_CPU_EMU) && defined(VJ_MARKOV_TREE_EMU))
#include "vj_dspark_markov_tree.hiph"
#endif
} // namespace vjdsparkv3
