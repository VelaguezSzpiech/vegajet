// SPDX-License-Identifier: AGPL-3.0-only
// Routing and grouping for compact expert records.
//   * Each lane sorts its 8 experts once with a 19-comparator optimal network
//     (descending key; exact ties order by lower expert id). The 10 global
//     rounds then only pop the head of the winning lane instead of rescanning
//     and clearing all 8 registers on every round. Sigmoid values are sorted
//     alongside keys, preserving the exact expf/sum/scale arithmetic.
// Group dispatch
//   * One 10-bit-packed shared record per expert replaces separate cnt[] and
//     base[] arrays: (token_prefix<<20)|(group_base<<10)|count (2 KiB LDS).
//   * The O(token/10) subtract loop is replaced by an exact shift-add
//     reciprocal (x*205>>11, exact for x<1024), no v_mul_lo_u32.
//   * The same pair-packed (token<<16 | group) wave scan is retained, so the
//     item layout, nitems, pad[0], and all maps are bit-identical; token slots
//     inside an expert's groups remain the only permitted permutation.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if M5N_GROUP != 4 && M5N_GROUP != 8
#error Expected groups of four or eight
#endif

namespace m5n {
inline constexpr uint32_t kExperts = 512, kTopK = 10, kLatent = 768, kItemTok = 4;
struct Item {
    uint32_t expert, ntok, tok[kItemTok], pad[2];
};
struct RouterArgs {
    const float* logits;
    const float* bias;
    int32_t* ids;
    float* w;
    float scale;
    Item* items;
    uint32_t* tokref;
    uint32_t* nitems;
};
struct PlanArgs {
    const int32_t* ids;
    Item* items;
    uint32_t* tokref;
    uint32_t* nitems;
    uint32_t M;
};
} // namespace m5n

using namespace m5n;
#ifndef M5N_LANE
#define M5N_LANE (threadIdx.x & 63u)
#endif
constexpr uint32_t kGShift = M5N_GROUP == 8 ? 3u : 2u;
constexpr float kNone = -3.4e38f;

__device__ __forceinline__ uint64_t wave_ballot(bool p) {
#ifdef M5N_EMU
    uint64_t m = p ? (uint64_t(1) << M5N_LANE) : 0ull;
    for (uint32_t o = 32; o; o >>= 1)
        m |= __shfl_xor(m, o, 64);
    return m;
#else
    return __builtin_amdgcn_ballot_w64(p);
#endif
}
__device__ __forceinline__ float wave_readlane(float v, uint32_t lane) {
#ifdef M5N_EMU
    return __shfl_xor(v, M5N_LANE ^ (lane & 63u), 64);
#else
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), int(lane)));
#endif
}
__device__ __forceinline__ uint32_t wave_readlane_u(uint32_t v, uint32_t lane) {
#ifdef M5N_EMU
    return __shfl_xor(v, M5N_LANE ^ (lane & 63u), 64);
#else
    return uint32_t(__builtin_amdgcn_readlane(int(v), int(lane)));
#endif
}
template <int C> struct ic {
    static constexpr int value = C;
};
template <int C> __device__ __forceinline__ float dppf(float x) {
#ifdef M5N_EMU
    return __shfl_xor(x, C == 1 ? 1u : C == 2 ? 2u : C == 7 ? 7u : C == 3 ? 3u : 15u, 64);
#else
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), C, 0xF, 0xF, false));
#endif
}
__device__ __forceinline__ float wave_max64(float v) {
#ifdef M5N_EMU
    for (uint32_t o = 1; o < 64; o <<= 1)
        v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
#else
    v = fmaxf(v, dppf<0xB1>(v));
    v = fmaxf(v, dppf<0x4E>(v));
    v = fmaxf(v, dppf<0x1B>(dppf<0x141>(v)));
    v = fmaxf(v, dppf<0x140>(dppf<0x141>(v)));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    return v;
#endif
}

// Exact floor(x/10) for x < 1024 without a vector MUL: 205/2048 > 1/10 and
// the excess is < 0.1/1024. 205*x built from shifts/adds.
__device__ __forceinline__ uint32_t div10_fast(uint32_t x) {
    const uint32_t a = x + (x << 2);        // 5*x
    return ((a << 5) + (a << 3) + a) >> 11; // 205*x >> 11
}

// One 64-lane wave picks one router row. Lane l owns experts l*8..l*8+7.
__device__ __forceinline__ void pick_row_fast(const float* logits, const float* bias, int32_t* ids, float* w,
                                              float scale, uint32_t t, uint32_t l) {
    const float* lg = logits + (t << 9);
    float kk[8], ss[8];
    uint32_t uu[8];
    const uint32_t b = l << 3;
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        const float4 x = *reinterpret_cast<const float4*>(lg + b + (h << 2));
        const float4 q = *reinterpret_cast<const float4*>(bias + b + (h << 2));
        const uint32_t o = h << 2;
        ss[o + 0] = 1.0f / (1.0f + expf(-x.x));
        kk[o + 0] = ss[o + 0] + q.x;
        uu[o + 0] = o + 0;
        ss[o + 1] = 1.0f / (1.0f + expf(-x.y));
        kk[o + 1] = ss[o + 1] + q.y;
        uu[o + 1] = o + 1;
        ss[o + 2] = 1.0f / (1.0f + expf(-x.z));
        kk[o + 2] = ss[o + 2] + q.z;
        uu[o + 2] = o + 2;
        ss[o + 3] = 1.0f / (1.0f + expf(-x.w));
        kk[o + 3] = ss[o + 3] + q.w;
        uu[o + 3] = o + 3;
    }
    // Optimal 19-comparator sorting network for 8 elements: descending key,
    // ascending local expert id on exact ties.
#define VJ_CMP(A, B)                                                                                                   \
    do {                                                                                                               \
        const uint32_t ia = (A), ib = (B);                                                                             \
        const bool sw = (kk[ib] > kk[ia]) || (kk[ib] == kk[ia] && uu[ib] < uu[ia]);                                    \
        const float ka = kk[ia], kb = kk[ib];                                                                          \
        const float sa = ss[ia], sb = ss[ib];                                                                          \
        const uint32_t ua = uu[ia], ub = uu[ib];                                                                       \
        kk[ia] = sw ? kb : ka;                                                                                         \
        kk[ib] = sw ? ka : kb;                                                                                         \
        ss[ia] = sw ? sb : sa;                                                                                         \
        ss[ib] = sw ? sa : sb;                                                                                         \
        uu[ia] = sw ? ub : ua;                                                                                         \
        uu[ib] = sw ? ua : ub;                                                                                         \
    } while (0)
    VJ_CMP(0, 1);
    VJ_CMP(2, 3);
    VJ_CMP(4, 5);
    VJ_CMP(6, 7);
    VJ_CMP(0, 2);
    VJ_CMP(1, 3);
    VJ_CMP(4, 6);
    VJ_CMP(5, 7);
    VJ_CMP(1, 2);
    VJ_CMP(5, 6);
    VJ_CMP(0, 4);
    VJ_CMP(1, 5);
    VJ_CMP(2, 6);
    VJ_CMP(3, 7);
    VJ_CMP(2, 4);
    VJ_CMP(3, 5);
    VJ_CMP(1, 2);
    VJ_CMP(3, 4);
    VJ_CMP(5, 6);
#undef VJ_CMP

    float sum = 0.0f, my_sig = 0.0f;
    uint32_t my_id = 0x7fffffffu;
#pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < kTopK; ++k) {
        const float best = kk[0];
        const float top = wave_max64(best);
        uint32_t id = 0x7fffffffu, wl = 64u;
        float ws = 0.0f;
        if (top > kNone) {
            const uint64_t hit = wave_ballot(best == top && best > kNone);
            if (hit) {
                wl = uint32_t(__builtin_ctzll(hit));
                ws = wave_readlane(ss[0], wl);
                id = (wl << 3) + wave_readlane_u(uu[0], wl);
            }
        }
        if (l == k) my_id = id, my_sig = ws;
        sum += ws;
        // Only the winning lane removes its head; all others keep their head.
        if (l == wl) {
#pragma unroll
            for (uint32_t i = 0; i < 7u; ++i)
                kk[i] = kk[i + 1u], ss[i] = ss[i + 1u], uu[i] = uu[i + 1u];
            kk[7] = kNone;
            ss[7] = 0.0f;
            uu[7] = 0u;
        }
    }
    if (l < kTopK) {
        const uint32_t off = (t << 3) + (t << 1) + l;
        ids[off] = int32_t(my_id);
        w[off] = my_sig / sum * scale;
    }
}

extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_pick(const RouterArgs a) {
    pick_row_fast(a.logits, a.bias, a.ids, a.w, a.scale, blockIdx.x, M5N_LANE);
}

// Group / plan: 1 workgroup of 256 threads, same 40-byte PlanArgs.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_group(const PlanArgs a) {
    // info[e] = (token_prefix << 20) | (group_base << 10) | count
    // Counts/prefix values are <= 640 for the supported 1..64 rows (<1024).
    __shared__ uint32_t info[kExperts], sums[4];
    const uint32_t t = threadIdx.x, n = (a.M << 3) + (a.M << 1), l = t & 63u, w = t >> 6;
    const uint32_t e = 2u * t;
    info[e] = info[e + 1u] = 0u;
    __syncthreads();
    uint32_t idx[2], pos[2];
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j)
        if (t + 256u * j < n) {
            const uint32_t fi = t + 256u * j;
            idx[j] = uint32_t(a.ids[fi]);
            pos[j] = atomicAdd(&info[idx[j]], 1u);
        }
    __syncthreads();
    const uint32_t c = info[e], d = info[e + 1u];
    const uint32_t gc = (c + M5N_GROUP - 1u) >> kGShift;
    const uint32_t gd = (d + M5N_GROUP - 1u) >> kGShift;
    const uint32_t x = (c << 16) + gc; // pair-packed (tokens<<16 | groups)
    const uint32_t y = (d << 16) + gd;
    uint32_t p = x + y;
#pragma unroll
    for (uint32_t k = 1; k < 64; k <<= 1) {
        const uint32_t v = __shfl_up(p, k, 64);
        if (l >= k) p += v;
    }
    if (l == 63u) sums[w] = p;
    __syncthreads();
    p += (w > 0u ? sums[0] : 0u) + (w > 1u ? sums[1] : 0u) + (w > 2u ? sums[2] : 0u);
    const uint32_t pe = p - x - y; // prefix before expert e
    const uint32_t pd = p - y;     // prefix before expert e+1
    info[e] = ((pe >> 16) << 20) | ((pe & 65535u) << 10) | c;
    info[e + 1u] = ((pd >> 16) << 20) | ((pd & 65535u) << 10) | d;
    if (t == 255u) *a.nitems = p & 65535u;
    __syncthreads();
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j)
        if (t + 256u * j < n) {
            const uint32_t fi = t + 256u * j, expert = idx[j], i = pos[j];
            const uint32_t u = info[expert];
            const uint32_t tokpre = u >> 20, grpbase = (u >> 10) & 1023u, cnt = u & 1023u;
            const uint32_t h = i & (M5N_GROUP - 1u);
            Item& it = a.items[grpbase + (i >> kGShift)];
            if (!h) {
                const uint32_t left = cnt - i;
                it.ntok = left < uint32_t(M5N_GROUP) ? left : uint32_t(M5N_GROUP);
                it.expert = expert;
                it.pad[0] = tokpre + i;
            }
            ((unsigned char*)it.tok)[((h >> 1) << 2) + (h & 1u)] = (unsigned char)div10_fast(fi);
            a.tokref[fi] = tokpre + i;
        }
}
