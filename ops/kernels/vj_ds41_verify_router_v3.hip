// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/vj_ds41_verify_router_v3.hpp"
#include <stddef.h>
#include <math.h>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define VJ_V3_INLINE __device__ __forceinline__
#define VJ_V3_UNROLL _Pragma("unroll")
#else
#define VJ_V3_INLINE inline
#define VJ_V3_UNROLL
#endif
#include "ops/kernels/vj_router_math.h"

namespace vjds41routerv3 {
namespace {
struct alignas(16) F4 { float x, y, z, w; };
struct alignas(16) U4 { uint32_t x, y, z, w; };
#if defined(__HIPCC__)
template<class T> using Global = T __attribute__((address_space(1)))*;
#else
template<class T> using Global = T*;
#endif

template<bool Stream, class T>
VJ_V3_INLINE T load4(Global<const T> p) {
#if defined(__HIPCC__)
    using Vec = uint32_t __attribute__((ext_vector_type(4)));
    const auto v = reinterpret_cast<Global<const Vec>>(p);
    if constexpr (Stream) return __builtin_bit_cast(T, __builtin_nontemporal_load(v));
    else return __builtin_bit_cast(T, *v);
#else
    T v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
#endif
}

VJ_V3_INLINE F4 bf16(uint32_t a, uint32_t b) {
    const uint32_t al = a << 16, ah = a & 0xffff0000u, bl = b << 16, bh = b & 0xffff0000u;
    return {__builtin_bit_cast(float, al), __builtin_bit_cast(float, ah),
            __builtin_bit_cast(float, bl), __builtin_bit_cast(float, bh)};
}

VJ_V3_INLINE float dot4(F4 w, F4 x, float s) {
    s = fmaf(w.x, x.x, s);
    s = fmaf(w.y, x.y, s);
    s = fmaf(w.z, x.z, s);
    return fmaf(w.w, x.w, s);
}

inline constexpr uint32_t kBfGroups = kDim / 8, kF32Groups = kDim / 4;

VJ_V3_INLINE float bf_dot(U4 w, Global<const F4> xp, float a) {
    const F4 x0 = load4<false>(xp), x1 = load4<false>(xp + 1);
    return dot4(bf16(w.z, w.w), x1, dot4(bf16(w.x, w.y), x0, a));
}

// Instead of splitting K (which changes rounding), assign each wave a pair of
// tokens. Every lane still owns the same columns as V2. For M > 2, the waves
// reuse one cooperatively loaded BF16 row in LDS. M=2 streams it directly.
template<bool Cached, bool Paired, class Lds>
VJ_V3_INLINE void bf_pair(LogitsArgs a, Global<const U4> wp, Lds cache, uint32_t tok,
                          uint32_t lane, float& a0, float& a1) {
    const auto xp = reinterpret_cast<Global<const F4>>(a.x) + tok * kF32Groups + 2u * lane;
#if defined(__HIPCC__)
#pragma unroll 1 // Two K stripes live at once spill on gfx906/TheRock 7.12.
#endif
    for (uint32_t c = 0; c < kBfGroups; c += kWave) {
        U4 w;
        if constexpr (Cached) w = cache[c + lane];
        else w = load4<true>(wp + c + lane);
        const auto p = xp + 2u * c;
        a0 = bf_dot(w, p, a0);
        if constexpr (Paired) a1 = bf_dot(w, p + kF32Groups, a1);
    }
}

VJ_V3_INLINE void accumulate_f32(LogitsArgs a, uint32_t row, uint32_t tid, float (&acc)[kMaxM]) {
    const auto xp = reinterpret_cast<Global<const F4>>(a.x) + tid;
    const auto wp = reinterpret_cast<Global<const F4>>(a.w) + row * kF32Groups + tid;
#if defined(__HIPCC__)
#pragma unroll 1
#endif
    for (uint32_t c = 0; c < kF32Groups; c += kF32Threads) {
        const F4 w = load4<true>(wp + c);
        VJ_V3_UNROLL
        for (uint32_t m = 0; m < kMaxM; ++m)
            if (m < a.M) acc[m] = dot4(w, load4<false>(xp + m * kF32Groups + c), acc[m]);
    }
}

VJ_V3_INLINE uint32_t ordinal(float sel) {
    uint32_t b = __builtin_bit_cast(uint32_t, sel);
    if (b == 0x80000000u) b = 0; // -0 and +0 tie, as in V2
    // Leave 0 for padding/retired keys, without changing V2's total order.
    return (b & 0x80000000u) ? (0u - b) : (b | 0x80000000u);
}

// Take the lowest expert ID among lanes attaining the max. Bands are laid out
// in increasing ID order, so the first nonempty ballot and first set bit suffice.
VJ_V3_INLINE uint32_t winner(uint64_t a, uint64_t b, uint64_t c) {
    return a ? static_cast<uint32_t>(__builtin_ctzll(a)) :
           b ? kWave + static_cast<uint32_t>(__builtin_ctzll(b)) :
           2u * kWave + static_cast<uint32_t>(__builtin_ctzll(c));
}

VJ_V3_INLINE bool valid_top(Top6Args a) {
    return a.M >= kMinM && a.M <= kMaxM && a.top_k && a.top_k <= kTopK &&
           a.gate_temp > 0 && a.logits && a.bias && a.ids && a.weights;
}

#if defined(__HIPCC__)
template<uint32_t Threads>
VJ_V3_INLINE void stage_bf(Global<const U4> src, U4* packed, uint32_t tid) {
    // Fixed-offset stripes let the compiler issue full-width loads together.
    VJ_V3_UNROLL
    for (uint32_t i = 0; i < (kBfGroups + Threads - 1) / Threads; ++i) {
        const uint32_t c = tid + i * Threads;
        if ((i + 1) * Threads <= kBfGroups || c < kBfGroups) packed[c] = load4<true>(src + c);
    }
}

template<uint32_t Mask>
VJ_V3_INLINE uint32_t exchange(uint32_t v) {
    if constexpr (Mask == 1 || Mask == 2)
        return __builtin_amdgcn_mov_dpp(v, Mask == 1 ? 0xB1 : 0x4E, 0xF, 0xF, true);
    else if constexpr (Mask < 32)
        return __builtin_amdgcn_ds_swizzle(v, (Mask << 10) | 0x1Fu);
    else
        return __shfl_xor(v, 32, kWave);
}

template<uint32_t Mask>
VJ_V3_INLINE float sum_tree(float v) {
    const float s = v + __uint_as_float(exchange<Mask>(__float_as_uint(v)));
    if constexpr (Mask == 1) return s;
    else return sum_tree<Mask / 2>(s);
}

template<uint32_t Mask>
VJ_V3_INLINE uint32_t max_tree(uint32_t v) {
    const uint32_t p = exchange<Mask>(v);
    const uint32_t s = v < p ? p : v;
    if constexpr (Mask == 1) return s;
    else return max_tree<Mask / 2>(s);
}

VJ_V3_INLINE float read_score(float x, uint32_t lane) {
    return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), lane));
}
#endif
} // namespace
} // namespace vjds41routerv3

#if defined(__HIPCC__) && !defined(VJ_DS41_VERIFY_ROUTER_V3_TOP6)
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_verify_router_logits_v3(const vjds41routerv3::LogitsArgs a) {
    using namespace vjds41routerv3;
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    if (row >= kRows || a.M < kMinM || a.M > kMaxM) return;
    const uint32_t lane = tid & (kWave - 1), wave = tid / kWave;
    auto out = reinterpret_cast<Global<float>>(a.logits) + row;
    if (a.w_fmt == 1u) {
        const auto src = reinterpret_cast<Global<const U4>>(a.w) + row * kBfGroups;
        __shared__ U4 packed[kBfGroups];
        const uint32_t tok = __builtin_amdgcn_readfirstlane(2u * wave);
        float a0 = 0, a1 = 0;
        if (a.M == 1) {
            bf_pair<false, false>(a, src, packed, tok, lane, a0, a1);
        } else if (a.M == 2) {
            bf_pair<false, true>(a, src, packed, tok, lane, a0, a1);
        } else {
            if (a.M >= 5) stage_bf<3 * kWave>(src, packed, tid);
            else stage_bf<2 * kWave>(src, packed, tid);
            __syncthreads();
            if (tok + 1 < a.M) bf_pair<true, true>(a, src, packed, tok, lane, a0, a1);
            else bf_pair<true, false>(a, src, packed, tok, lane, a0, a1);
        }
        const float s0 = sum_tree<32>(a0);
        const float s1 = sum_tree<32>(a1);
        if (lane == 0) {
            __builtin_nontemporal_store(s0, out + tok * kLogitsStride);
            if (tok + 1 < a.M) __builtin_nontemporal_store(s1, out + (tok + 1) * kLogitsStride);
        }
        __builtin_amdgcn_s_waitcnt(0);
        return;
    }
    float acc[kMaxM]{};
    accumulate_f32(a, row, tid, acc);
    __shared__ float partial[kMaxM][kF32Threads / kWave];
    VJ_V3_UNROLL
    for (uint32_t m = 0; m < kMaxM; ++m) {
        if (m < a.M) {
            const float s = sum_tree<32>(acc[m]);
            if (lane == 0) partial[m][wave] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        VJ_V3_UNROLL
        for (uint32_t m = 0; m < kMaxM; ++m) {
            if (m < a.M) {
                const auto* p = partial[m];
                __builtin_nontemporal_store(((p[0] + p[1]) + p[2]) + p[3], out + m * kLogitsStride);
            }
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#elif defined(__HIPCC__)
extern "C" __global__ __launch_bounds__(64, 6)
void vj_ds41_verify_router_top6_v3(const vjds41routerv3::Top6Args a) {
    using namespace vjds41routerv3;
    const uint32_t tok = blockIdx.x, lane = threadIdx.x;
    if (tok >= a.M || !valid_top(a)) return;
    const auto logits = reinterpret_cast<Global<const float>>(a.logits) + tok * kLogitsStride + lane;
    const auto bias = reinterpret_cast<Global<const float>>(a.bias) + lane;
    float score[3]{};
    uint32_t ord[3]{};
    // Each expert is scored once. The winners' unbiased scores travel in
    // registers, not in a second load or through a second transcendental.
    VJ_V3_UNROLL
    for (uint32_t band = 0; band < 3; ++band) {
        if (band * kWave + lane < kRows) {
            const float z = logits[band * kWave];
            score[band] = vj_sqrtsoftplus(a.gate_temp == 1.0f ? z : z / a.gate_temp);
            ord[band] = ordinal(score[band] + bias[band * kWave]);
        }
    }

    int my_id = -1;
    float raw = 0;
    float sum = 0;
#pragma unroll 1
    for (uint32_t j = 0; j < a.top_k; ++j) {
        uint32_t best = ord[0] < ord[1] ? ord[1] : ord[0];
        best = max_tree<32>(best < ord[2] ? ord[2] : best);
        const uint64_t b0 = __ballot(ord[0] == best);
        const uint64_t b1 = __ballot(ord[1] == best);
        const uint64_t b2 = __ballot(ord[2] == best);
        const uint32_t id = winner(b0, b1, b2);
        const float local = id < kWave ? score[0] : id < 2 * kWave ? score[1] : score[2];
        const float s = read_score(local, id & (kWave - 1));
        sum += s;
        if (j == lane) { my_id = static_cast<int>(id); raw = s; }
        if (id == lane) ord[0] = 0;
        if (id == lane + kWave) ord[1] = 0;
        if (id == lane + 2 * kWave) ord[2] = 0;
    }
    if (lane < kTopK) {
        auto ids = reinterpret_cast<Global<int32_t>>(a.ids) + tok * kTopK;
        auto weights = reinterpret_cast<Global<float>>(a.weights) + tok * kTopK;
        const float weight = lane < a.top_k ? vj_router_weight(raw, sum + VJ_TOPK_RENORM_EPS, a.route_scale) : 0.0f;
        if (a.top_p > 0.0f) {
            int idx[kTopK], out_idx[kTopK];
            float w[kTopK], out_w[kTopK];
            VJ_V3_UNROLL
            for (uint32_t j = 0; j < kTopK; ++j) {
                idx[j] = __builtin_amdgcn_readlane(my_id, j);
                w[j] = read_score(weight, j);
            }
            const int ke = vj_router_finish_weights<kTopK>(idx, w, a.top_k, a.route_scale,
                a.top_p, a.min_k, a.renorm_after_top_p, out_idx, out_w);
            if (lane == 0) {
                VJ_V3_UNROLL
                for (uint32_t j = 0; j < kTopK; ++j) {
                    __builtin_nontemporal_store(out_idx[j], ids + j);
                    __builtin_nontemporal_store(out_w[j], weights + j);
                }
                if (a.k_eff) __builtin_nontemporal_store(ke, reinterpret_cast<Global<int32_t>>(a.k_eff) + tok);
            }
        } else {
            __builtin_nontemporal_store(my_id, ids + lane);
            __builtin_nontemporal_store(weight, weights + lane);
            if (lane == 0 && a.k_eff)
                __builtin_nontemporal_store(static_cast<int32_t>(a.top_k), reinterpret_cast<Global<int32_t>>(a.k_eff) + tok);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#else
// Replay the GPU ownership, arithmetic, wave tree and ballot retirement offline.
static bool vj_ds41_verify_router_logits_v3_cpu_run(vjds41routerv3::LogitsArgs a) {
    using namespace vjds41routerv3;
    if (!supports_logits(a.M, kRows, kDim, a.logits_stride, a.w_fmt, a.fast) || !a.x || !a.w || !a.logits)
        return false;
    auto out = reinterpret_cast<float*>(a.logits);
    const bool bf = a.w_fmt == 1u;
    const uint32_t n = bf ? kWave : kF32Threads;
    for (uint32_t r = 0; r < kRows; ++r) {
        float lanes[kF32Threads][kMaxM]{};
        if (bf) {
            const auto* wp = reinterpret_cast<const U4*>(a.w) + r * kBfGroups;
            U4 cache[kBfGroups];
            if (a.M > 2) for (uint32_t i = 0; i < kBfGroups; ++i) cache[i] = load4<true>(wp + i);
            for (uint32_t m = 0; m < a.M; m += 2)
                for (uint32_t l = 0; l < kWave; ++l) {
                    if (a.M == 1) bf_pair<false, false>(a, wp, cache, m, l, lanes[l][m], lanes[l][m + 1]);
                    else if (a.M == 2) bf_pair<false, true>(a, wp, cache, m, l, lanes[l][m], lanes[l][m + 1]);
                    else if (m + 1 < a.M) bf_pair<true, true>(a, wp, cache, m, l, lanes[l][m], lanes[l][m + 1]);
                    else bf_pair<true, false>(a, wp, cache, m, l, lanes[l][m], lanes[l][m + 1]);
                }
        } else {
            for (uint32_t t = 0; t < n; ++t) accumulate_f32(a, r, t, lanes[t]);
        }
        for (uint32_t m = 0; m < a.M; ++m) {
            for (uint32_t w = 0; w < n; w += kWave)
                for (uint32_t mask = kWave / 2; mask; mask >>= 1)
                    for (uint32_t l = 0; l < mask; ++l)
                        lanes[w + l][m] += lanes[w + l + mask][m];
            out[m * kLogitsStride + r] = bf ? lanes[0][m] :
                ((lanes[0][m] + lanes[64][m]) + lanes[128][m]) + lanes[192][m];
        }
    }
    return true;
}

static bool vj_ds41_verify_router_top6_v3_cpu_run(vjds41routerv3::Top6Args a) {
    using namespace vjds41routerv3;
    if (!valid_top(a)) return false;
    const auto* bias = reinterpret_cast<const float*>(a.bias);
    for (uint32_t m = 0; m < a.M; ++m) {
        const auto* lg = reinterpret_cast<const float*>(a.logits) + m * kLogitsStride;
        uint32_t ord[3 * kWave]{};
        float score[kRows];
        for (uint32_t r = 0; r < kRows; ++r) {
            score[r] = vj_sqrtsoftplus(a.gate_temp == 1.0f ? lg[r] : lg[r] / a.gate_temp);
            ord[r] = ordinal(score[r] + bias[r]);
        }
        int idx[kTopK]{};
        float raw[kTopK]{};
        for (uint32_t j = 0; j < a.top_k; ++j) {
            uint32_t best = 0;
            for (const uint32_t q : ord) if (best < q) best = q;
            uint64_t votes[3]{};
            for (uint32_t r = 0; r < kRows; ++r)
                if (ord[r] == best) votes[r / kWave] |= uint64_t{1} << (r % kWave);
            const uint32_t id = winner(votes[0], votes[1], votes[2]);
            ord[id] = 0;
            idx[j] = static_cast<int>(id);
            raw[j] = score[id];
        }
        const int ke = vj_router_weights<kTopK>(idx, raw, a.top_k, a.route_scale, a.top_p, a.min_k,
            a.renorm_after_top_p, reinterpret_cast<int32_t*>(a.ids) + m * kTopK,
            reinterpret_cast<float*>(a.weights) + m * kTopK);
        if (a.k_eff) reinterpret_cast<int32_t*>(a.k_eff)[m] = ke;
    }
    return true;
}
#endif
#undef VJ_V3_INLINE
#undef VJ_V3_UNROLL
